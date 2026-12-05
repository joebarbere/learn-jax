import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="52 · JEPA and models that decide")


@app.cell
def _():
    import marimo as mo
    import sys

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj
    from learnjax import rosetta

    ex = lj.load_exercises(mo.notebook_dir())
    sys.path.insert(0, str(mo.notebook_dir()))
    import models as M
    return M, ex, jax, jnp, lj, mo, np, plt, rosetta


@app.cell
def _(M, np):
    # results written by train.py (None until that stage has run)
    ij_r = M.read_json(M.RUNS / "ijepa" / "results.json")
    _f = M.RUNS / "ijepa" / "probe_logits.npz"
    ij_logits = dict(np.load(_f)) if _f.exists() else None
    sweep_r = M.read_json(M.RUNS / "llm" / "sweep.json")
    llm_r = M.read_json(M.RUNS / "llm" / "results.json")
    return ij_logits, ij_r, llm_r, sweep_r


@app.cell
def _(mo):
    mo.md(r"""
    # 52 · Predicting in embedding space: JEPA, and models that decide (2022–2026)

    **Take first:** Module 15 (attention), Module 43 (vision transformers) and Module 20 (fine-tuning).

    **Goal:** almost everything in this course learns by predicting the data itself: the next token, the next
    pixel, the noise in an image. Yann LeCun has argued for years that this is the wrong target, because most of
    the detail in the world is unpredictable and a model shouldn't spend its capacity on it. His alternative is
    the **joint-embedding predictive architecture (JEPA)**: hide part of the input and predict the hidden part's
    *embedding*, a summary the model chooses itself, instead of its pixels or tokens. This module builds one
    small enough to train while you read, shows the failure that makes it hard (collapse), tests the language-model
    version on regular expressions, and ends with a different departure from text generation: models that answer
    with a decision and a probability, and how to check whether that probability can be trusted.

    **You will:** draw I-JEPA's masks · train a small I-JEPA on Fashion-MNIST and probe what it learned · make it
    collapse on purpose and see why the slow target encoder prevents it · read the LLM-JEPA result on NL-RX with
    SmolLM2-135M · measure a classifier's calibration and fix it with one number.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    Self-supervised learning grew up in the **2010s** around two ideas: reconstruct what was hidden (BERT's masked
    words in 2018, then **MAE**'s masked pixels in 2021), or pull together two views of the same image and push apart
    different images (**SimCLR**, 2020), with **BYOL** (2020) showing a slowly moving copy of the network could
    replace the negatives. In **2022** Yann LeCun's position paper *A Path Towards Autonomous Machine Intelligence*
    proposed predicting in representation space as the basis for world models that can plan. **I-JEPA** (Assran
    et al., 2023) made it work for images without hand-designed augmentations, **V-JEPA 2** (2025) for video and
    robot planning, and **LLM-JEPA** (Huang, LeCun and Balestriero, 2025) added it to language-model fine-tuning.
    Calibration, this module's other half, is older: Guo et al. (2017) showed modern networks had become
    overconfident and fixed most of it with one parameter.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · Three things to predict

    Hide part of an image and ask a network to deal with the hidden part. There are three ways to score it:

    | the model predicts | example | what it must get right | the risk |
    |---|---|---|---|
    | the hidden **pixels** | MAE (He et al., 2021) | every pixel, texture and bit of noise | capacity spent on detail nobody needs |
    | whether two views **match** | SimCLR, BYOL | which images belong together | needs hand-made augmentations to define "same" |
    | the hidden part's **embedding** | I-JEPA | a summary of the hidden part | collapse: a constant summary is trivially predictable |

    The third is a JEPA. An encoder turns the visible part (the **context**) into embeddings; a **predictor** turns
    those into guesses for the embeddings of the hidden parts (the **targets**); and a second copy of the encoder
    produces the real target embeddings from the whole image. Because the loss lives in embedding space, the model
    decides what the summary keeps. The I-JEPA paper's own ablation is the argument: the same model scored 66.9% on
    ImageNet with 1% of the labels when it predicted the target encoder's embeddings, and 40.7% when it predicted
    pixels (Assran et al. 2023, Table 7).

    **The masks matter too.** I-JEPA hides **4 target blocks**, each covering 15-20% of the image with an aspect
    ratio between 0.75 and 1.5, and shows **one context block** of 85-100% of the image with every target patch
    removed. Big, contiguous targets force the predictor to reason about objects, not interpolate neighbouring
    pixels: random patch masking scored 17.6% on the same benchmark against multi-block's 54.2% (Table 6).

    Our images are 28 × 28 Fashion-MNIST pictures, cut into a 7 × 7 grid of 4 × 4 patches.
    """)
    return


@app.cell
def _(M):
    data = M.load_fashion()
    return (data,)


@app.cell
def _(M, data, ex, lj, mo, np, plt):
    _a = lj.attempt(ex.block_mask, 1, 2, 2, 3)
    if not _a.ok:
        _out = _a.view(mo)
    elif not np.array_equal(np.asarray(_a.value), M.block(1, 2, 2, 3)):
        _out = mo.callout(mo.md("`block_mask(1, 2, 2, 3)` doesn't match the reference: check rows vs columns."),
                          kind="warn")
    else:
        _rng = np.random.default_rng(3)
        _ctx, _tgt = M.sample_masks(_rng, 3)
        _fig, _axs = plt.subplots(1, 3, figsize=(8.4, 3))
        for _i, _ax in enumerate(_axs):
            _img = data["x_train"][_i]
            _ax.imshow(_img, cmap="gray")
            _over = np.zeros((7, 7, 4))
            _over[_ctx[_i].reshape(7, 7)] = (0.25, 0.6, 1.0, 0.35)
            for _k, _c in enumerate(((1, 0.5, 0.2), (1, 0.85, 0.2), (0.4, 0.9, 0.4), (0.9, 0.4, 0.9))):
                _m = _tgt[_i, _k].reshape(7, 7)
                _over[_m] = (*_c, 0.45)
            _ax.imshow(np.kron(_over, np.ones((4, 4, 1))), interpolation="nearest")
            _ax.set(xticks=[], yticks=[], title=f"context: {_ctx[_i].sum()} of 49 patches")
        _fig.tight_layout()
        _out = mo.vstack([mo.md("**`block_mask`** ✅. Three training images with their masks: the blue patches are "
                                "the context the encoder sees; the four coloured blocks are the targets to predict "
                                "(they may overlap). All four targets in a batch share one shape, as in the paper."),
                          _fig])
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · I-JEPA, small

    Three networks, all small vision transformers (Module 43) over the 49 patch tokens:

    * the **context encoder** (4 layers, width 128) reads only the context patches. Masked positions are kept in
      the array but no attention reaches them, so the result is exactly what the kept patches alone would give,
      with every shape fixed for [`jit`](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html#jax.jit);
    * the **predictor** (2 layers, width 64, narrower as in the paper) gets the context embeddings plus, at each
      target block's positions, one shared learnable **mask token** with that position's embedding. It runs once
      per target block and outputs a 128-wide embedding for each masked patch;
    * the **target encoder** has the context encoder's shape and reads the whole image. It is not trained by the
      optimizer. After every step its weights move a little toward the context encoder's: an
      **exponential moving average** (EMA), $\bar\theta \leftarrow m\,\bar\theta + (1-m)\,\theta$, with $m$ rising
      from 0.996 to 1.0 over training as in the paper.

    The loss is the squared error between predicted and target embeddings on the target patches only, with the
    targets layer-normalised (as the official code does) and **no gradient flowing into them**. The paper writes
    squared error; its [code](https://github.com/facebookresearch/ijepa) uses smooth L1 (Huber), which is half the
    squared error for small differences and grows linearly for large ones. This module follows the paper. Your
    turn: the EMA step and the loss.
    """)
    return


@app.cell
def _(ex, jnp, lj, mo, np):
    _t = {"w": jnp.ones((2, 2)), "layers": [jnp.zeros(3)]}
    _o = {"w": jnp.full((2, 2), 5.0), "layers": [jnp.ones(3)]}
    _a = lj.attempt(ex.ema_update, _t, _o, 0.996)
    if not _a.ok:
        _out = _a.view(mo)
    else:
        _ok = np.allclose(_a.value["w"], 1.016) and np.allclose(_a.value["layers"][0], 0.004)
        _half = np.log(0.5) / np.log(0.996)
        _out = mo.md(f"""
    **`ema_update`** {"✅" if _ok else "⚠️ (expected w = 1.016, layers = 0.004)"}. At $m$ = 0.996 the target keeps
    99.6% of itself each step: an old update's influence halves every {_half:.0f} steps. That lag is the point. The
    target encoder is a slowly drifting average of recent context encoders, so the predictor chases a target that
    moves less than it does, and (section 3) that is what stops the trivial solution.
    """) if _ok else mo.callout(mo.md("`ema_update` gave the wrong mix: it should be m · target + (1 − m) · online."),
                                kind="warn")
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "EMA of weights (target encoder)", solves="ema_update")
    return


@app.cell
def _(M, ex, jax, jnp, lj, mo):
    _k = jax.random.split(jax.random.key(0), 3)
    _p, _t = jax.random.normal(_k[0], (4, 49, 8)), jax.random.normal(_k[1], (4, 49, 8))
    _m = jax.random.bernoulli(_k[2], 0.3, (4, 49))
    _a = lj.attempt(ex.jepa_loss, _p, _t, _m)
    if not _a.ok:
        _out = _a.view(mo)
    else:
        _ref = float(M.jepa_loss(_p, _t, _m))
        _gt = jax.grad(lambda t: ex.jepa_loss(_p, t, _m))(_t)
        _ok_val = abs(float(_a.value) - _ref) < 1e-5
        _ok_sg = float(jnp.abs(_gt).sum()) == 0.0
        _out = mo.md(f"""
    **`jepa_loss`**: {float(_a.value):.4f} (reference {_ref:.4f}) {"✅" if _ok_val else "⚠️"} · gradient into the target
    {"is zero ✅" if _ok_sg else "is **not** zero ⚠️: wrap the target in [`jax.lax.stop_gradient`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html#jax.lax.stop_gradient)"}.
    """)
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "JEPA loss: masked squared error in embedding space", solves="jepa_loss")
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Training it.** 800 steps of 128 images (about a minute on the RX 7600 XT, under two passes over the
    training set), AdamW with warmup and cosine decay. Each step samples fresh masks. Watch two numbers: the loss,
    and the **spread** of the target encoder's embeddings over a fixed batch of test images (the standard deviation
    of the normalised embeddings, × √128, so 1 means "as spread out as random vectors" and 0 means "every image
    gets the same embedding").
    """)
    return


@app.cell
def _(M, data):
    live_params, live_target, live_hist = M.train_jepa(data, steps=800, batch=128, log_every=50)
    return live_hist, live_params, live_target


@app.cell
def _(live_hist, mo, plt):
    _fig, _axs = plt.subplots(1, 2, figsize=(8.4, 2.8))
    _s = [r["step"] for r in live_hist]
    _axs[0].plot(_s, [r["loss"] for r in live_hist])
    _axs[0].set(xlabel="step", ylabel="loss", yscale="log", title="prediction error (embedding space)")
    _axs[1].plot(_s, [r["std"] for r in live_hist])
    _axs[1].set(xlabel="step", ylabel="spread", ylim=(0, 1.1), title="embedding spread (1 = random, 0 = collapsed)")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"""
    The loss falls from {live_hist[0]['loss']:.2f} to {live_hist[-1]['loss']:.3f} while the spread stays at
    {live_hist[-1]['std']:.2f}: the predictions improve without the embeddings giving up their differences.
    """)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    **What did it learn?** Self-supervised features are judged by a **linear probe** (Module 37): freeze the
    encoder, average its patch embeddings into one 128-number vector per image, and fit a logistic regression on
    the labels it never saw. Two baselines: the same encoder untrained (random weights, a surprisingly strong
    baseline for a transformer), and a logistic regression on the 784 raw pixels.
    """)
    return


@app.cell
def _(M, data, jax, live_target):
    _f = lambda e: (M.features(e, data["x_train"]), M.features(e, data["x_test"]))  # noqa: E731
    _tr, _te = _f(live_target)
    acc_live, logits_live = M.linear_probe(_tr, data["y_train"], _te, data["y_test"])
    _p0, _ = M.init_jepa(jax.random.key(1))
    _tr0, _te0 = _f(_p0["enc"])
    acc_rand, _ = M.linear_probe(_tr0, data["y_train"], _te0, data["y_test"])
    acc_px, _ = M.linear_probe(data["x_train"].reshape(-1, 784), data["y_train"], data["x_test"].reshape(-1, 784),
                               data["y_test"])
    return acc_live, acc_px, acc_rand, logits_live


@app.cell
def _(acc_live, acc_px, acc_rand, ij_r, mo, plt):
    _rows = f"""
    | features | dimensions | linear-probe test accuracy |
    |---|---|---|
    | raw pixels | 784 | {100 * acc_px:.1f}% |
    | untrained encoder | 128 | {100 * acc_rand:.1f}% |
    | I-JEPA, 800 steps (this cell's run) | 128 | **{100 * acc_live:.1f}%** |
    """
    if ij_r is None:
        _out = mo.md(_rows + "\n*Run `train.py --ijepa` (about 25 minutes) for a longer run probed as it trains.*")
    else:
        _j = [p for p in ij_r["probes"] if p["name"].startswith("I-JEPA")]
        _base = {p["name"]: p["acc"] for p in ij_r["probes"] if not p["name"].startswith("I-JEPA")}
        _fig, _ax = plt.subplots(figsize=(5.6, 3))
        _ax.plot([p["step"] for p in _j], [100 * p["acc"] for p in _j], marker="o", label="I-JEPA target encoder")
        _ax.axhline(100 * _base["raw pixels"], ls="--", color="gray", label="raw pixels")
        _ax.axhline(100 * _base["untrained encoder"], ls=":", color="gray", label="untrained encoder")
        _ax.set(xlabel=f"training step (batch {ij_r['batch']})", ylabel="probe accuracy (%)",
                title="linear probe during the long run")
        _ax.legend(fontsize=8)
        _fig.tight_layout()
        _out = mo.vstack([mo.md(_rows), _fig, mo.md(f"""
    The long run ({ij_r['steps']:,} steps of {ij_r['batch']}, {ij_r['minutes']:.0f} minutes) ends at
    **{100 * _j[-1]['acc']:.1f}%**, against {100 * _base['untrained encoder']:.1f}% for the untrained encoder and
    {100 * _base['raw pixels']:.1f}% for raw pixels.
    """)])
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Reading the table honestly.** Fashion-MNIST is small, centred and nearly noise-free, so raw pixels are a strong
    linear baseline, and 128 averaged numbers from a 0.8-million-parameter encoder trained for minutes have to work
    hard to match 784 pixels. The minute-long run above lands between the untrained encoder and the pixels:
    predicting embeddings alone, with no labels and no augmentations, already made a random encoder better. The
    long run, given about 20 minutes, passes the pixels with 128 numbers instead of 784, a sixth of the
    dimensions. I-JEPA's advantage in the paper appears at scale: a ViT-H/14 reached 79.3% ImageNet
    linear-probe accuracy in 300 epochs against MAE's 77.2% in 1,600 (Table 1).
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · Collapse

    Why the slow target encoder? Take it away: let the target embeddings come from the context encoder itself, with
    gradients flowing through both sides. The loss asks the predictor's output to equal the encoder's output, and
    there is a perfect answer that needs no understanding at all: map every image to the same vector. Both sides
    then agree everywhere, the loss is zero, and the features are worthless. This is **representation collapse**,
    the central problem of every method that compares embeddings (I-JEPA calls it "the main challenge", §2).
    Methods avoid it differently: negatives (SimCLR), a stop-gradient plus a slow target (BYOL, I-JEPA), or explicit
    variance terms (VICReg). Below, the same model trains for 300 steps both ways.
    """)
    return


@app.cell
def _(M, data):
    coll_hist = M.train_jepa(data, steps=300, batch=128, collapse=True, log_every=25)[2]
    return (coll_hist,)


@app.cell
def _(M, coll_hist, data, ex, jnp, lj, live_hist, live_params, mo, plt):
    _z = jnp.asarray(M.features(live_params["enc"], data["x_test"][:512]))
    _a = lj.attempt(ex.feature_std, _z)
    _fig, _axs = plt.subplots(1, 2, figsize=(8.4, 2.8))
    for _h, _lab in ((live_hist, "EMA target + stop-gradient"), (coll_hist, "target = encoder itself")):
        _s = [r["step"] for r in _h if r["step"] <= 300]
        _axs[0].plot(_s, [r["loss"] for r in _h if r["step"] <= 300], label=_lab)
        _axs[1].plot(_s, [r["std"] for r in _h if r["step"] <= 300], label=_lab)
    _axs[0].set(xlabel="step", ylabel="loss", yscale="log", title="loss")
    _axs[1].set(xlabel="step", ylabel="spread", ylim=(0, 1.1), title="embedding spread")
    _axs[1].legend(fontsize=8)
    _fig.tight_layout()
    if not _a.ok:
        _check = _a.view(mo)
    else:
        _ok = abs(float(_a.value) - float(M.feature_std(_z))) < 1e-5
        _check = mo.md(f"**`feature_std`** on 512 test images: {float(_a.value):.4f} "
                       f"{'✅' if _ok else '⚠️ (reference %.4f)' % float(M.feature_std(_z))}")
    mo.vstack([_check, _fig, mo.md(f"""
    Without the slow target the loss drops to {coll_hist[-1]['loss']:.4f}, far below the healthy run's, and that
    is the warning sign, not success: the spread falls from {coll_hist[0]['std']:.2f} to {coll_hist[-1]['std']:.3f}.
    The encoder now says almost the same thing about every image. A self-supervised loss can't tell you on its own
    whether the model learned; the spread (or a probe) can.
    """)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · LLM-JEPA: two views of the same thing

    Language has natural pairs of views too: a description and the code that implements it, a question and its
    answer. **LLM-JEPA** (Huang, LeCun and Balestriero, 2025; [paper](https://arxiv.org/abs/2509.14252),
    [code](https://github.com/galilai-group/llm-jepa)) keeps ordinary fine-tuning and adds a JEPA term:

    $$\mathcal L = \mathcal L_{\text{next token}}(\text{regex} \mid \text{prompt}) \;+\; \lambda\,\bigl(1 - \cos(\mathrm{Pred}(\mathrm{Enc}(\text{text})),\ \mathrm{Enc}(\text{regex}))\bigr)$$

    * **Enc** is the language model itself: the last layer's hidden state at the last token of a view. The text view
      is the description alone, the code view the regex alone, each its own forward pass.
    * **Pred** is the language model too: the text view ends in $k$ new **[PRED]** tokens, and the embedding is read
      at the last one. With shared weights there is no separate predictor network.
    * The distance is cosine; the paper's ablation found plain $\ell_2$ collapsed (2.2% accuracy, Table 3).

    Its test bed is NL-RX (Locascio et al., 2016), English descriptions and their regular expressions, which Module
    27 already used. On NL-RX-SYNTH the paper reports Llama-3.2-1B going from 57.3% to 71.5% exact match with
    $\lambda$ = 1 and one [PRED] token, and smaller gains or none for other models (OLMo-2-1B: 87.1% → 87.5%).

    `train.py --llm` repeats the experiment at about a ninth of that size, SmolLM2-135M, full fine-tuning for 4 epochs
    on the 8,000 training examples at the learning rate `--sweep` picked for *plain* fine-tuning (as the paper did),
    two seeds each, scored by exact match on all 2,000 test regexes. Your turn first: the JEPA term.
    """)
    return


@app.cell
def _(ex, jax, jnp, lj, mo):
    _k = jax.random.split(jax.random.key(4), 2)
    _a0, _b0 = jax.random.normal(_k[0], (6, 16)), jax.random.normal(_k[1], (6, 16))
    _att = lj.attempt(ex.cosine_jepa_loss, _a0, _b0)
    if not _att.ok:
        _out = _att.view(mo)
    else:
        _cos = (_a0 * _b0).sum(-1) / (jnp.linalg.norm(_a0, axis=-1) * jnp.linalg.norm(_b0, axis=-1))
        _ref = float(1 - _cos.mean())
        _same = float(ex.cosine_jepa_loss(_a0, 2 * _a0))
        _ok = abs(float(_att.value) - _ref) < 1e-5 and abs(_same) < 1e-5
        _out = mo.md(f"**`cosine_jepa_loss`** {'✅' if _ok else '⚠️'}: {float(_att.value):.4f} for random pairs "
                     f"(reference {_ref:.4f}), {_same:.1e} for pairs pointing the same way.")
    _out
    return


@app.cell
def _(llm_r, mo, np, sweep_r):
    if llm_r is None:
        _out = mo.md("*Run `train.py --sweep` and then `train.py --llm` (about 1 hour 15 minutes together) for "
                     "the results.*")
    else:
        _runs = llm_r["runs"]
        _arms = ("plain", "llm-jepa")
        _em = {a: [100 * r["test_exact_match"] for r in _runs if r["arm"] == a] for a in _arms}
        _rows = "\n".join(f"| {a} | " + " | ".join(f"{x:.1f}%" for x in _em[a]) +
                          f" | **{np.mean(_em[a]):.1f}%** | {np.mean([r['minutes'] for r in _runs if r['arm'] == a]):.0f} min |"
                          for a in _arms)
        _seeds = " | ".join(f"seed {r['seed']}" for r in _runs if r["arm"] == "plain")
        _sw = ("" if sweep_r is None else "Learning-rate sweep (plain fine-tuning, 2 epochs, 1,000 held-out training "
               "examples): " + ", ".join(f"{r['lr']:g} → {100 * r['val_exact_match']:.1f}%" for r in sweep_r["runs"])
               + f"; chosen **{sweep_r['best_lr']:g}**" + (" (the largest rate tried, so the sweep did not bracket the best "
               "one; both arms share it, so the comparison is fair, but a higher rate might lift both)."
               if sweep_r["best_lr"] == max(r["lr"] for r in sweep_r["runs"]) else "."))
        _d = np.mean(_em["llm-jepa"]) - np.mean(_em["plain"])
        _spread = max(max(v) - min(v) for v in _em.values())
        _ex = _runs[-1]["examples"][:4]
        _exr = "\n".join(f"| {q} | `{t}` | `{p}` |" for q, t, p in _ex)
        _out = mo.md(f"""
    {_sw}

    | fine-tuning | {_seeds} | mean | training time |
    |---|{"---|" * len(_em["plain"])}---|---|
    {_rows}

    LLM-JEPA minus plain: **{_d:+.1f} points** of exact match, with up to {_spread:.1f} points between seeds of the
    same arm. {"With two seeds per arm, a difference smaller than the seed-to-seed spread is not evidence either way." if abs(_d) < _spread else "The gap is larger than the spread between seeds, though two seeds per arm is still thin evidence."}
    The JEPA arm costs about {np.mean([r['minutes'] for r in _runs if r['arm'] == 'llm-jepa']) / max(np.mean([r['minutes'] for r in _runs if r['arm'] == 'plain']), 1e-9):.1f}× the training time
    (two extra forward passes per step; the paper's "loss dropout" trick skips the JEPA term on some steps to cut this).

    A few test descriptions, the true regex and the LLM-JEPA model's answer (seed {_runs[-1]['seed']}):

    | description | true regex | model |
    |---|---|---|
    {_exr}
    """)
    _out
    return


@app.cell
def _(M, llm_r, mo, np):
    _dir = M.RUNS / "llm"
    _files = {"before fine-tuning": ["emb-before.npz"],
              "plain fine-tuning": sorted(p.name for p in _dir.glob("emb-plain-s*.npz")),
              "LLM-JEPA": sorted(p.name for p in _dir.glob("emb-llm-jepa-s*.npz"))}
    if llm_r is None or not all(_files.values()):
        _out = mo.md("")
    else:
        def _stats(names):
            rs = [M.view_stats(*(lambda z: (z["text"], z["code"]))(np.load(_dir / n))) for n in names]
            return {k: np.mean([r[k] for r in rs]) for k in rs[0]}
        _rep = {name: _stats(names) for name, names in _files.items()}
        _rows = "\n".join(f"| {name} | {r['raw_matched']:.3f} | {r['raw_shuffled']:.3f} | {100 * r['spread']:.1f}% | "
                           f"{r['centered_matched']:.3f} | {r['centered_shuffled']:.3f} | {100 * r['retrieval']:.1f}% |"
                           for name, r in _rep.items())
        _res = {a: np.mean([r["heldout_residual"] for r in llm_r["runs"] if r["arm"] == a]) for a in ("plain", "llm-jepa")}
        _j, _b = _rep["LLM-JEPA"], _rep["before fine-tuning"]
        _out = mo.md(f"""
    **Did the views line up, or collapse?** The paper reports that LLM-JEPA makes the text view's embedding close to
    a linear function of the code view's; its evidence is that the singular values of (text − code) shrink. But
    the JEPA term only asks each pair's two embeddings to point the same way, and section 3 showed one cheap way
    to satisfy a loss like that: make every embedding the same. The question is which happened. On all 2,000 test
    pairs (mean over seeds):

    | model | cosine with **its own** code view | with **another pair's** | spread | own, mean removed | another's, mean removed | own code view is the nearest |
    |---|---|---|---|---|---|---|
    {_rows}

    * **The raw cosines can't tell the two apart.** Even before fine-tuning, a description is almost as close to
      an unrelated regex (column 2) as to its own (column 1): a language model's hidden states share one large
      common direction, so every cosine is high. After LLM-JEPA both columns read
      {_j['raw_matched']:.4f}.
    * **Spread** is how far the embeddings sit from their mean, as a fraction of their length. LLM-JEPA shrank it
      from {100 * _b['spread']:.0f}% to **{100 * _j['spread']:.1f}%**: the last-token embeddings of both views
      collapsed towards a single vector. That alone drives (text − code) towards zero, so shrinking singular values
      are not evidence of a linear map by themselves.
    * **Something pair-specific survives.** With the shared direction subtracted, the matched cosine is
      {_j['centered_matched']:.3f} against {_j['centered_shuffled']:.3f} for unrelated pairs, a little above the
      {_b['centered_matched']:.3f} before fine-tuning; plain fine-tuning lost it. It is small: the nearest code view
      is the right one {100 * _j['retrieval']:.1f}% of the time (chance is 0.05%).
    * A least-squares map fitted on 1,500 pairs predicts the other 500 code views no better after LLM-JEPA
      (relative residual {_res['llm-jepa']:.2f}) than after plain fine-tuning ({_res['plain']:.2f}).

    Collapse did no harm to generation here, because the next-token loss trains every *other* position. But a
    JEPA loss near zero (about 0.00005 by the end) was mostly the model finding the cheap solution. That is why
    every JEPA method needs a guard against collapse: I-JEPA has its EMA target and stop-gradient, VICReg its
    variance term, and this model only the next-token loss on the other positions.
    """)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · Models that decide

    JEPA leaves generation behind on the input side: it predicts summaries, not data. Another departure leaves it
    behind on the output side. **Jev**, which TypeSafe AI released in 2026, is presented as a *decision model*:
    instead of writing text it answers a typed question about a situation with a typed value and a probability
    ([Wikipedia](https://en.wikipedia.org/wiki/Jev_(AI_model)); [The Register](https://www.theregister.com/ai-and-ml/2026/09/16/typesafe-ai-debuts-model-for-machines-that-plays-doom/5296711)).
    You ask it typed questions about a `state` (text, JSON or a list of strings): `noul` (yes or no), `choice`
    (unordered options), `score` (ordered options), and in version 1.14 an experimental `box` for images. Each
    question comes back as a probability distribution over its options, all questions in parallel (so one can't
    depend on another's answer), and the convenient fields (the chosen option, a probability-weighted score, a
    confidence) are computed from that distribution by fixed formulas, not by the model. Its architecture, weights
    and training method ("reinforcement learning for calibrated decisions"; a loss that penalizes miscalibration,
    perhaps the Brier score, is suspected but unconfirmed) are not published, so there is nothing here to rebuild.
    TypeSafe describes it as transformer-based; outside observers have guessed at an open-weight LLM underneath
    (a competitor, Modaic, argued from response times and token counts for Qwen3.5-35B-A3B, which commenters
    disputed and TypeSafe's own "neither small nor an LLM" contradicts), so treat that as open. The headline speed
    claim, 70–500 ms and 40–200× faster than frontier LLMs, comes from TypeSafe's own workflows, which its notes say
    "may be biased compared to real-world tasks". Independent results are mixed. On a 50-way classification
    of security weaknesses in code it beat six open-weight language models and traded wins with a frontier model,
    at 55.9× lower estimated cost (Rezvani, Behrouzi and Sadeghi, [JevVibe](https://arxiv.org/abs/2609.34963)); as a
    configuration tuner, conventional optimizers ranked first in six of eight comparisons and established
    predictors beat it in seven (Gong and Zhang, [arXiv 2611.33190](https://arxiv.org/abs/2611.33190)).

    What *can* be checked, for Jev or for any model whose answer is a decision with a probability, is whether the
    probability means what it says. That is **calibration**: among all the answers given with 80% confidence, about
    80% should be right. Guo et al. (2017) found that deep classifiers had become *over*confident as they grew,
    measured it with the **expected calibration error**, and fixed most of it with **temperature scaling**: divide
    the logits by one number $T$ fitted on held-out data.

    The JEPA thread meets this one in LeCun's 2022 proposal: a world model that predicts in embedding space, plus a
    cost that scores predicted outcomes, so an agent decides by imagining the consequences of each option. V-JEPA 2
    did a small version of that: post-trained on under 62 hours of robot video, it chose arm movements by comparing
    predicted embeddings with the embedding of a goal image, zero-shot, on Franka arms in two labs (Assran et al.,
    2025). Here we stay small: the probe from section 2 is a 10-way decision model, and we check its probabilities;
    then we build a decision model of Jev's shape out of a language model, and check that.
    """)
    return


@app.cell
def _(M, data, ex, ij_logits, lj, logits_live, mo, np):
    _lg, _src = ((ij_logits["logits"], "the long run's probe") if ij_logits is not None
                 else (logits_live, "this lesson's 800-step probe"))
    _y = data["y_test"]
    _probs = M.softmax_np(_lg)
    _a = lj.attempt(ex.ece, _probs, _y)
    calib = {"logits": _lg, "src": _src}
    if not _a.ok:
        _out = _a.view(mo)
    else:
        _ref = M.ece(_probs, _y)
        _ok = abs(_a.value - _ref) < 1e-6
        _out = mo.md(f"**`ece`** on {_src}'s 10,000 test predictions: {100 * _a.value:.2f}% "
                     f"{'✅' if _ok else '⚠️ (reference %.2f%%)' % (100 * _ref)}")
    _out
    return (calib,)


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "expected calibration error (ECE)", solves="ece")
    return


@app.cell
def _(M, calib, data, mo, np, plt):
    _lg, _y = calib["logits"], data["y_test"]
    _fit, _held = np.arange(0, 10000, 2), np.arange(1, 10000, 2)          # fit T on half, judge on the other half
    _T = M.fit_temperature(_lg[_fit], _y[_fit])
    _p0, _p1 = M.softmax_np(_lg[_held]), M.softmax_np(_lg[_held] / _T)
    _e0, _e1 = M.ece(_p0, _y[_held]), M.ece(_p1, _y[_held])
    _acc = (_p0.argmax(-1) == _y[_held]).mean()
    _fig, _ax = plt.subplots(figsize=(4.6, 4))
    _ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="perfect calibration")
    for _p, _lab in ((_p0, f"as trained (ECE {100 * _e0:.1f}%)"), (_p1, f"T = {_T:.2f} (ECE {100 * _e1:.1f}%)")):
        _r = M.reliability(_p, _y[_held])
        _ax.plot([c for c, _, _ in _r], [a for _, a, _ in _r], marker="o", ms=4, label=_lab)
    _ax.set(xlabel="confidence (top probability)", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1),
            title="reliability diagram, 5,000 held-out images")
    _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    _dir = ("over" if _T > 1 else "under")
    mo.vstack([_fig, mo.md(f"""
    Points below the diagonal are overconfident (the model said 90% and was right less often); above it,
    underconfident. Fitting one temperature on the other half of the test set gives **T = {_T:.2f}**: the probe
    was {_dir}confident{", but only slightly: T this close to 1 barely changes the probabilities" if abs(_T - 1) < 0.1 else ", and dividing its logits by T moves the curve towards the diagonal"}, ECE
    {100 * _e0:.1f}% → **{100 * _e1:.1f}%**. Accuracy stays at {100 * _acc:.1f}%, because dividing every logit by
    the same positive number never changes which one is largest. A linear probe trained with plain cross-entropy is
    usually already close; Guo et al.'s large networks were not, and LLMs' token probabilities and stated
    confidences raise the same question again (Tian et al., 2023,
    [Just Ask for Calibration](https://arxiv.org/abs/2305.14975)). For a decision model it is the first thing to
    measure: a decision is only as useful as the probability attached to it.
    """)])
    return


@app.cell
def _(M, ex, lj, mo, np):
    _p = M.RUNS / "decisions" / "arc.npz"
    mo.stop(not _p.exists(), mo.callout(mo.md(
        "**A decision model from a language model** needs one GPU run (about 2 minutes): "
        "`containers/run.sh python modules/52-jepa/train.py --decisions`."), kind="warn"))
    _d = np.load(_p)
    _n = _d["n_choices"]
    dec = {"choice": (np.where(np.arange(5)[None] < _n[:, None], _d["choice_logits"].astype(np.float64), -1e9),
                      _d["answer"]),
           "noul": (_d["noul_logits"].astype(np.float64), _d["noul_y"])}
    _q = np.arange(len(_d["answer"]))
    dec_split = {"choice": (_q[_q % 2 == 0], _q[_q % 2 == 1]),           # fit T on even questions, judge on odd
                 "noul": (np.r_[2 * _q[_q % 2 == 0], 2 * _q[_q % 2 == 0] + 1],
                          np.r_[2 * _q[_q % 2 == 1], 2 * _q[_q % 2 == 1] + 1])}
    _ex = M.softmax_np(dec["choice"][0][:3])
    _f = [lj.attempt(ex.decision_fields, list(_ex[i][:int(_n[i])]), "choice") for i in range(3)]
    _s = lj.attempt(ex.decision_fields, [0.05, 0.15, 0.5, 0.25, 0.05], "score")
    mo.vstack([mo.md(r"""
    **A decision model from a language model.** Jev's interface does not need a new kind of network to try out:
    any model that gives probabilities for a fixed set of answers fits it. `train.py --decisions` asks
    Qwen2.5-1.5B-Instruct (the model of Modules 50 and 58) 1,200 ARC-Easy science questions twice, as two of Jev's
    question types, and keeps only the logits of the allowed answers at the first answer token, so nothing is
    generated:

    * as a **`choice`**: the question with lettered options; the distribution over the letters;
    * as a **`noul`**: "Question: … Proposed answer: … Is the proposed answer correct?", once with the right option
      and once with a wrong one; the distribution over *Yes* and *No*.

    **Your turn:** `decision_fields`, the fields an API derives from a distribution. The first three `choice`
    answers, then a `score` question on a five-point scale:
    """), *[f.view(mo) for f in _f], _s.view(mo)])
    return dec, dec_split


@app.cell
def _(M, dec, dec_split, ex, lj, mo, np, plt):
    _rows, _fig, _axs = [], *plt.subplots(1, 2, figsize=(8.4, 3.6))
    _bri = None
    for _ax, (_k, _name) in zip(_axs, (("choice", "choice (A–E)"), ("noul", "noul (yes / no)"))):
        _L, _Y = dec[_k]
        _fit, _held = dec_split[_k]
        _T = M.fit_temperature(_L[_fit], _Y[_fit])
        _p0, _p1 = M.softmax_np(_L[_held]), M.softmax_np(_L[_held] / _T)
        _y = _Y[_held]
        if _bri is None:
            _bri = lj.attempt(ex.brier, _p0, _y)
        _rows.append(f"| {_name} | {100 * (_p0.argmax(-1) == _y).mean():.1f}% | {100 * _p0.max(-1).mean():.1f}% | "
                     f"{100 * M.ece(_p0, _y):.1f}% → {100 * M.ece(_p1, _y):.1f}% | "
                     f"{M.brier(_p0, _y):.3f} → {M.brier(_p1, _y):.3f} | {_T:.2f} |")
        _ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
        for _p, _lab in ((_p0, "as asked"), (_p1, f"T = {_T:.2f}")):
            _r = M.reliability(_p, _y, n_bins=10)
            _ax.plot([c for c, _, _ in _r], [a for _, a, _ in _r], marker="o", ms=3, label=_lab)
        _ax.set(xlabel="confidence", ylabel="accuracy", xlim=(0, 1), ylim=(0, 1), title=_name)
        _ax.legend(fontsize=8, loc="upper left")
    _fig.tight_layout()
    _L, _Y = dec["noul"]
    _g = _L[:, 1] - _L[:, 0]
    _yes_right, _yes_wrong = (_g[_Y == 1] > 0).mean(), (_g[_Y == 0] > 0).mean()
    _t = "\n".join(_rows)
    mo.vstack([_fig, mo.md(f"""
    Temperatures fitted on half the questions, everything judged on the other half (600 `choice` and 1,200 `noul`
    answers):

    | question type | accuracy | mean confidence | ECE, as asked → scaled | Brier, as asked → scaled | T |
    |---|---|---|---|---|---|
    {_t}

    The same model, the same questions, two interfaces, two different decision makers. Asked to pick a letter it is
    right 91% of the time but almost always near-certain: overconfident, like Guo et al.'s networks, and one
    temperature brings its average confidence down to its accuracy. Asked whether a proposed answer is right, it
    is far worse, because it is a skeptic: it says *Yes* to only {100 * _yes_right:.0f}% of the right answers (and
    {100 * _yes_wrong:.0f}% of the wrong ones), still with high confidence. Calibration after the fact fixes the
    confidence, not the skepticism: the scaled `noul` model knows it is often wrong but is still often wrong. Which
    is the point of measuring both: a decision model is the interface *and* the probabilities behind it, and both
    need checking on the decisions you will actually ask for.

    **Your turn:** `brier`, the other standard measure. ECE asks only whether confidence matches accuracy (it
    depends on how you bin, and a model that always says 25% on a four-way task, and is right a quarter of the time,
    scores a perfect 0); the Brier score is
    the squared distance to the one-hot answer, which can only be minimized by probabilities that are both honest
    and sharp. It is a *proper* scoring rule, the kind of loss Jev's training is suspected to use. Yours on the
    `choice` answers as asked:
    """), _bri.view(mo) if _bri is not None else mo.md("")])
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "Brier score", solves="brier")
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"The target encoder needs labels, and the EMA supplies them": "a",
                 "Without a slow, stop-gradient target, mapping every input to the same embedding makes the loss "
                 "zero; the EMA target removes that shortcut": "b",
                 "The EMA makes training faster because the target encoder skips the backward pass": "c"},
        label="**Check yourself:** why does I-JEPA's target encoder trail the context encoder as an EMA?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("No labels anywhere: the targets are the model's own embeddings of the full image."),
                        kind="warn"),
        "b": mo.callout(mo.md("Right. Section 3's collapsed run is that shortcut: zero loss, no information."),
                        kind="success"),
        "c": mo.callout(mo.md("It does skip the backward pass, but that's a side effect. Section 3 shows what goes "
                              "wrong without it."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(52))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Yann LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) —
      the 2022 position paper: world models, JEPA, and planning with a cost, in plain language.
    * Meta AI, [ijepa](https://github.com/facebookresearch/ijepa) — the official I-JEPA code, including the
      multi-block mask collator this module's `sample_masks` follows.
    * Hai Huang, Yann LeCun, Randall Balestriero, [llm-jepa](https://github.com/galilai-group/llm-jepa) — the
      LLM-JEPA code and the NL-RX copy used here; its README describes the loss-dropout trick for the extra cost.
    * Meta AI, [V-JEPA 2](https://ai.meta.com/research/publications/v-jepa-2-self-supervised-video-models-enable-understanding-prediction-and-planning/)
      — video pretraining at a million-hour scale and zero-shot robot planning with the same idea.
    * Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Weinberger, [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
      — reliability diagrams, ECE and temperature scaling, the basis of section 5.

    **Next:** this is the newest module; Module 00b's timeline shows where JEPA sits among the rest.
    """)
    return


if __name__ == "__main__":
    app.run()
