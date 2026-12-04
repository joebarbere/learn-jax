import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="53 · Changing the picture, not the network")


@app.cell
def _():
    import marimo as mo
    import sys
    import time

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj
    from learnjax import rosetta

    ex = lj.load_exercises(mo.notebook_dir())
    sys.path.insert(0, str(mo.notebook_dir()))
    import models as M
    import train as T
    return M, T, ex, jax, jnp, lj, mo, np, plt, rosetta, time


@app.cell
def _(mo):
    mo.md(r"""
    # 53 · Changing the picture, not the network: saliency, adversarial examples, DeepDream and style transfer (2013–2016)

    **Take first:** Module 12 (convolutional networks) and Module 03 (autodiff).

    **Goal:** every model so far learned by changing its weights to fit the data. This module freezes a network
    someone else trained, VGG19 on ImageNet, and changes the *image* instead. It is the same [`jax.grad`](https://docs.jax.dev/en/latest/_autosummary/jax.grad.html#jax.grad), pointed
    at a different argument, and it turns a classifier into four different tools: a map of which pixels it looks
    at, a way to fool it with changes you can't see, a machine that draws what it half-sees (DeepDream), and a
    painter that repaints a photo in the style of Van Gogh or Hokusai (neural style transfer). Then a second
    network learns to do the painting in one pass, a few milliseconds instead of a few seconds.

    **You will:** load VGG19's 20 million convolution weights into plain JAX · draw saliency maps · flip VGG19's
    answer with an adversarial image no one can tell from the original · dream on a photo, layer by layer ·
    capture a painting's style in Gram matrices · repaint photos by optimisation, with Adam and L-BFGS · run
    style networks trained by `train.py` and time them against the optimisation.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    By **2013** convolutional networks had won ImageNet (Module 12), and people wanted to know what they had
    learned. Simonyan, Vedaldi and Zisserman took the gradient of a class score with respect to the pixels: one
    picture showed where the network looked, and gradient *ascent* drew what it was looking for. The same year
    Szegedy and colleagues used the input gradient the other way and found **adversarial examples**: nudges too
    small to see that change the answer; Goodfellow, Shlens and Szegedy (2014) reduced the attack to one step.
    In **June 2015** Google's **DeepDream** blog post turned the visualisation into art that went viral, and in
    **August 2015** Gatys, Ecker and Bethge's *A Neural Algorithm of Artistic Style* split a picture into content
    (deep features) and style (correlations between features), using Simonyan and Zisserman's 2014 **VGG**
    network. Within a year, Johnson, Alahi and Fei-Fei (2016) trained a network to apply a style in one pass, and
    apps like Prisma put it on phones. Stanford's CS 20 course taught style transfer as its TensorFlow assignment.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(M, jax):
    vgg_p = M.load_vgg19()
    class_names = M.classes()
    photos = M.content_images(256)
    photos224 = M.content_images(224)
    style_imgs = M.styles(256)
    vgg_logits = jax.jit(lambda im: M.logits(vgg_p, im))
    n_conv = sum(w.size + b.size for w, b in vgg_p["conv"])
    n_fc = sum(w.size + b.size for w, b in vgg_p["fc"])
    return class_names, n_conv, n_fc, photos, photos224, style_imgs, vgg_logits, vgg_p


@app.cell
def _(M, class_names, jax, jnp, mo, n_conv, n_fc, np, photos224, vgg_logits):
    _x = jnp.stack(list(photos224.values()))
    _p = np.asarray(jax.nn.softmax(vgg_logits(_x)))
    _rows = []
    for _i, _k in enumerate(photos224):
        _top = np.argsort(-_p[_i])[:3]
        _rows.append(f"| {_k} | " + " · ".join(f"{class_names[t]} {100 * _p[_i, t]:.0f}%" for t in _top) + " |")
    _rows = "\n".join(_rows)
    mo.md(f"""
    ## 1 · A network you didn't train

    **VGG19** (Simonyan and Zisserman, 2014) is sixteen 3×3 convolutions in five blocks, each block ending in a
    2×2 max-pool, then three fully connected layers that pick one of ImageNet's 1,000 classes. Its weights come
    from torchvision (BSD licence) through Hugging Face as a safetensors file, and `models.load_vgg19` turns them
    into a plain pytree: each convolution kernel transposed from PyTorch's (out, in, h, w) to JAX's (h, w, in, out),
    and the first fully connected layer, which PyTorch stores as a 7×7 convolution, flattened in the NHWC order
    JAX uses. **{n_conv / 1e6:.1f} million** parameters in the convolutions and **{n_fc / 1e6:.1f} million** in the
    head: the head is most of the 575 MB, and everything after section 3 throws it away.

    Five photos from COCO (Module 43's dataset), resized to 224 × 224, and VGG19's top three guesses:

    | COCO image | top 3 |
    |---|---|
    {_rows}

    It knows skiing. The tennis team became a volleyball, a living room a restaurant: ImageNet's classes are
    objects, so a scene gets named after whatever object in it the network is surest of. Every pixel value here
    is in [0, 1]; `models.vgg` subtracts ImageNet's mean and divides by its standard deviation itself, so every
    gradient below is a gradient with respect to the picture as you see it. (ImageNet's mean pixel: red
    {M.MEAN[0]:.3f}, green {M.MEAN[1]:.3f}, blue {M.MEAN[2]:.3f}.)
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · The gradient with respect to the picture

    Training asks: how should each *weight* change to lower the loss? `jax.grad` answers it for whichever argument
    comes first. Put the image first and the same machinery answers a new question: how would each **pixel**
    change the output? For a class score $S_k(x)$, the gradient $\partial S_k / \partial x$ has the shape of the
    image. Where it is large, a small change in that pixel moves the score a lot. Simonyan et al. (2013) called
    its absolute value, maxed over the colour channels, a **saliency map**.

    **Your turn:** `saliency(f, img, k)`: the gradient of `f(img)[k]`, its absolute value, the maximum over the
    last axis. Below, each photo's saliency for its top class.
    """)
    return


@app.cell
def _(ex, jax, jnp, lj, mo, np, photos224, plt, vgg_logits):
    _f = lambda im: vgg_logits(im[None])[0]  # noqa: E731
    _keys = [785, 1268, 632]
    _a = lj.attempt(lambda: [ex.saliency(_f, jnp.asarray(photos224[k]), int(_f(jnp.asarray(photos224[k])).argmax()))
                             for k in _keys])
    if _a.ok:
        _fig, _ax = plt.subplots(2, 3, figsize=(8.4, 5.6))
        for _j, (_k, _s) in enumerate(zip(_keys, _a.value)):
            _s = np.asarray(_s)
            _ax[0, _j].imshow(photos224[_k])
            _ax[1, _j].imshow(_s / np.percentile(_s, 99.5), cmap="magma", vmin=0, vmax=1)
            for _r in (0, 1):
                _ax[_r, _j].axis("off")
        _fig.suptitle("top: the photo · bottom: |∂ score / ∂ pixel| for VGG19's top class", fontsize=9)
        _fig.tight_layout()
        _shape = np.asarray(_a.value[0]).shape
        _out = mo.vstack([_fig, mo.md(f"""
    `saliency` ✅: one ({_shape[0]}, {_shape[1]}) map per photo, one backward pass each. Honestly read, these
    are noisy. The skier's legs and skis stand out, the most "ski"-like part of the picture. The bridge and
    the bedroom ("bookcase") give no single bright object: the evidence is spread over the whole scene, and the
    bedroom's window, a plain patch of leaves, is one of the darkest regions. Raw gradients are known to be
    noisy (SmoothGrad, Smilkov et al. 2017, averages them over noisy copies of the image), and how much a pixel
    *could* move the score is not the same as how much it *does*.
    Module 48's attribution patching uses the same first-order idea on a language model's activations. Each map is clipped at its own 99.5th percentile, so brightness compares pixels
    within a photo, not across photos.
    """)])
    else:
        _out = _a.view(mo)
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · The same gradient, used to fool it

    Saliency asked which pixels matter. An attacker asks which tiny change would hurt most. Take the gradient of
    the **loss** (cross-entropy against the true label) with respect to the image, and move every pixel a step
    ε in the direction that *raises* it. Goodfellow, Shlens and Szegedy (2014) took only the sign of the gradient,
    so every pixel moves by exactly ε: the **fast gradient sign method (FGSM)**,

    $$x' = \operatorname{clip}_{[0,1]}\big(x + \epsilon\,\operatorname{sign}(\nabla_x \ell(f(x), y))\big).$$

    Their argument for why one step is enough: a network is close to linear in its input, and a change of ε in
    each of 150,000 pixel values, each lined up with the weights, adds up to a large change in the output, even
    though no single pixel moves visibly. One grey level is $\epsilon = 1/255$.

    **Your turn:** `fgsm(f, img, label, eps)`.
    """)
    return


@app.cell
def _(class_names, ex, jax, jnp, lj, mo, np, photos224, plt, vgg_logits):
    _f = lambda im: vgg_logits(im[None])[0]  # noqa: E731
    _x = jnp.asarray(photos224[785])
    _lab = int(_f(_x).argmax())
    _eps = [0.5, 1, 2, 4]
    _a = lj.attempt(lambda: [ex.fgsm(_f, _x, _lab, e / 255) for e in _eps])
    if _a.ok:
        _rows, _probs = [], []
        for _e, _xa in zip(_eps, _a.value):
            _p = np.asarray(jax.nn.softmax(_f(_xa)))
            _t = int(_p.argmax())
            _rows.append(f"| {_e:g}/255 | {float(jnp.abs(_xa - _x).max()) * 255:.1f} | {class_names[_t]} "
                         f"({100 * _p[_t]:.0f}%) | {100 * _p[_lab]:.1f}% |")
            _probs.append(_p)
        _p0 = np.asarray(jax.nn.softmax(_f(_x)))
        _xa = np.asarray(_a.value[1])
        _fig, _ax = plt.subplots(1, 3, figsize=(8.4, 3))
        _ax[0].imshow(np.asarray(_x))
        _ax[0].set_title(f"{class_names[_lab]} {100 * _p0[_lab]:.0f}%", fontsize=9)
        _ax[1].imshow(_xa)
        _t1 = int(_probs[1].argmax())
        _ax[1].set_title(f"{class_names[_t1]} {100 * _probs[1][_t1]:.0f}%", fontsize=9)
        _ax[2].imshow(np.clip(0.5 + 60 * (_xa - np.asarray(_x)), 0, 1))
        _ax[2].set_title("the difference × 60", fontsize=9)
        for _q in _ax:
            _q.axis("off")
        _fig.tight_layout()
        _rows = "\n".join(_rows)
        _out = mo.vstack([mo.md(f"""
    `fgsm` ✅. The skier, VGG19's surest answer ({100 * _p0[_lab]:.0f}% "{class_names[_lab]}"), after one FGSM step:

    | ε | largest pixel change (grey levels) | VGG19 now says | probability left on "{class_names[_lab]}" |
    |---|---|---|---|
    {_rows}
    """), _fig, mo.md(r"""
    At one grey level, a change no screen or eye can show, the prediction flips with high confidence. The
    difference image (magnified 60 times) looks like noise but isn't: it is the sign of the gradient, the
    direction that matters most to this particular network. Larger ε doesn't always help the attack more (one
    step overshoots), which is why stronger attacks take many small steps (projected gradient descent, Madry et
    al. 2017). Defences exist, mainly training on adversarial examples, and they cost accuracy; the problem is
    not solved for image models. The same search, run over a language model's input tokens, is how Zou et al.
    (2023) found suffixes that make chat models ignore their refusal training (Module 50 uses their AdvBench
    prompts).
    """)])
    else:
        _out = _a.view(mo)
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "adversarial example: fast gradient sign method", solves="fgsm")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · Making it see more: feature visualisation and DeepDream

    Flip the sign once more: instead of lowering a score, *raise* an internal one. Pick a layer, measure how
    strongly it fires ($\tfrac{1}{N}\sum a^2$ over its activations, or the mean of one channel) and climb its
    gradient with respect to the image. From grey noise this draws what a channel detects (**feature
    visualisation**); from a photo it amplifies whatever the layer already half-sees (**DeepDream**: Mordvintsev,
    Olah and Tyka's *Inceptionism*, 2015).

    Raw gradient ascent mostly adds high-frequency noise the network happens to like. The 2015 recipe has three
    fixes, all in `models.dream`: **normalise** each step so it moves pixels by about the same amount whatever
    the layer's gradient scale; **jitter**, rolling the image by a random shift before each step and back after,
    so patterns that only work at one exact pixel offset don't accumulate; and **octaves**, starting on a small
    copy of the image and working up to full size, so large structures form first.

    **Your turn:** `dream_step(grad, img, lr)`: $x + \text{lr}\cdot g / (\operatorname{mean}\lvert g\rvert +
    10^{-8})$, clipped to [0, 1]. Below it runs 3 octaves × 20 steps at three depths of VGG19.
    """)
    return


@app.cell
def _(M, ex, jnp, lj, mo, np, photos, plt, time, vgg_p):
    _layers = ("conv3_1", "conv4_2", "conv5_1")
    _check = lj.attempt(ex.dream_step, jnp.ones((1, 2, 2, 3)), jnp.full((1, 2, 2, 3), 0.5), 0.1)
    if _check.ok:
        _t0 = time.perf_counter()
        _d = [M.dream(vgg_p, photos[632], layer=l, step_fn=ex.dream_step) for l in _layers]
        _secs = time.perf_counter() - _t0
        _fig, _ax = plt.subplots(1, 4, figsize=(10, 2.8))
        _ax[0].imshow(photos[632])
        _ax[0].set_title("photo", fontsize=9)
        for _q, _l, _im in zip(_ax[1:], _layers, _d):
            _q.imshow(_im)
            _q.set_title(_l, fontsize=9)
        for _q in _ax:
            _q.axis("off")
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md(f"""
    `dream_step` ✅ ({_secs:.1f} s for the three, 60 forward and backward passes each). The early layer,
    `conv3_1`, traces every edge in bright colour stripes: the textures it detects. `conv4_2` grows eyes all
    over the duvet and the shelves. `conv5_1`, near the top, draws whole heads, frog- and lizard-like here
    (ImageNet's 1,000 classes include hundreds of animals; DeepDream's original network, GoogLeNet, was famous
    for dogs). The network doesn't see animals in the bedroom; it was asked to make a layer fire harder, and
    eyes and faces are among the things that make its late layers fire hardest.
    """)])
    else:
        _out = _check.view(mo)
    _out
    return


@app.cell
def _(M, ex, jnp, lj, mo, np, plt, vgg_p):
    _ch = [7, 21, 38, 97]
    _check = lj.attempt(ex.dream_step, jnp.ones((1, 2, 2, 3)), jnp.full((1, 2, 2, 3), 0.5), 0.1)
    if _check.ok:
        _grey = np.full((160, 160, 3), 0.5, np.float32) + np.random.default_rng(0).normal(0, 0.02, (160, 160, 3))
        _v = [M.dream(vgg_p, np.clip(_grey, 0, 1).astype(np.float32), layer="conv4_1", channel=c, steps=40,
                      lr=0.02, octaves=2, step_fn=ex.dream_step) for c in _ch]
        _fig, _ax = plt.subplots(1, 4, figsize=(10, 2.7))
        for _q, _c, _im in zip(_ax, _ch, _v):
            _q.imshow(_im)
            _q.set_title(f"conv4_1, channel {_c}", fontsize=9)
            _q.axis("off")
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md(r"""
    The same loop from flat grey, maximising one channel of `conv4_1` each: what that channel responds to,
    drawn by the network itself. Channel 7 draws arches, channel 38 cauliflower-like clumps; channels 21 and 97
    mix eyes with other shapes, the polysemantic neurons Module 37 met and Module 47's sparse autoencoders try to
    untangle. Olah, Mordvintsev and Schubert's
    2017 Distill article shows how much stronger regularisation (transformation robustness, a decorrelated colour
    space) sharpens these pictures.
    """)])
    else:
        _out = mo.md("")
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · Style as statistics

    Gatys, Ecker and Bethge's question: which of a layer's numbers describe *what* is in an image, and which
    describe *how* it is painted? The activations themselves, $F \in \mathbb R^{HW \times C}$ at a deep layer,
    say what is where: that is **content**. Throw away the *where* and keep only which channels fire together,

    $$G = \tfrac{1}{HW}\, F^\top F \in \mathbb R^{C \times C}, \qquad G_{cd} = \operatorname{mean}_p F_{pc} F_{pd},$$

    the **Gram matrix**, and what's left is texture: brush strokes, colours, the swirl of the stars, with no
    layout. They had used the same statistic for **texture synthesis** a few months earlier: start from noise
    and change the image until its Gram matrices at five layers (`conv1_1` … `conv5_1`) match a painting's.

    **Your turn:** `gram_matrix(f)` for a batch (N, H, W, C) → (N, C, C).
    """)
    return


@app.cell
def _(ex, jnp, lj, mo, np):
    _f = jnp.asarray(np.random.default_rng(3).random((1, 6, 5, 4)), jnp.float32)
    _a = lj.attempt(ex.gram_matrix, _f)
    if _a.ok:
        _perm = np.random.default_rng(4).permutation(30)
        _g2 = ex.gram_matrix(_f.reshape(1, 30, 4)[:, _perm].reshape(1, 6, 5, 4))
        _same = float(jnp.abs(_a.value - _g2).max())
        _ref = np.asarray(_f).reshape(30, 4)
        _err = float(np.abs(np.asarray(_a.value)[0] - _ref.T @ _ref / 30).max())
        _out = mo.md(f"`gram_matrix` ✅: matches $F^\\top F / HW$ to {_err:.1e}, and shuffling the 30 positions "
                     f"changes it by {_same:.1e}. Position is gone; only co-occurrence is left.")
    else:
        _out = _a.view(mo)
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "Gram matrix of features (style)", solves="gram_matrix")
    return


@app.cell
def _(mo):
    mo.md(r"""
    Optimising pixels directly through a network also adds speckle: patterns at the pixel scale that move the
    features but that no painter made. A third, small term charges for it, the **total variation**: the mean
    squared difference between each pixel and its neighbour below and to the right.

    **Your turn:** `total_variation(img)` for (N, H, W, C); a direction with no neighbours adds 0.
    """)
    return


@app.cell
def _(ex, jnp, lj, mo, np):
    _rng = np.random.default_rng(5)
    _smooth = jnp.asarray(np.linspace(0, 1, 32)[None, :, None, None] * np.ones((1, 32, 32, 3)), jnp.float32)
    _noisy = jnp.clip(_smooth + jnp.asarray(_rng.normal(0, 0.1, _smooth.shape), jnp.float32), 0, 1)
    _a = lj.attempt(lambda: (ex.total_variation(_smooth), ex.total_variation(_noisy)))
    if _a.ok:
        _out = mo.md(f"`total_variation` ✅: a smooth ramp scores {float(_a.value[0]):.5f}; the same ramp plus "
                     f"noise of standard deviation 0.1 scores {float(_a.value[1]):.4f}, "
                     f"{float(_a.value[1]) / float(_a.value[0]):.0f}× more.")
    else:
        _out = _a.view(mo)
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "total variation (smoothness penalty)", solves="total_variation")
    return


@app.cell
def _(M, ex, lj, mo, np, photos, plt, style_imgs, time, vgg_p):
    _ok = lj.attempt(lambda: (ex.gram_matrix(np.ones((1, 2, 2, 3), np.float32)),
                              ex.total_variation(np.ones((1, 2, 2, 3), np.float32))))
    if _ok.ok:
        _t0 = time.perf_counter()
        texture, _h = M.stylize_by_optimization(vgg_p, photos[1268], style_imgs["starry_night"][0], steps=300,
                                                init="noise", w_content=0.0, w_tv=0.0, gram_fn=ex.gram_matrix,
                                                tv_fn=ex.total_variation)
        _secs = time.perf_counter() - _t0
        _fig, _ax = plt.subplots(1, 2, figsize=(6.4, 3.2))
        _ax[0].imshow(style_imgs["starry_night"][0])
        _ax[0].set_title("The Starry Night (1889)", fontsize=9)
        _ax[1].imshow(texture)
        _ax[1].set_title("noise, after 300 steps of matching Gram matrices", fontsize=9)
        for _q in _ax:
            _q.axis("off")
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md(f"""
    Texture synthesis ({_secs:.1f} s, Adam, 300 steps at 256 × 256, your `gram_matrix`): the brush strokes,
    the swirls and small yellow stars are all there, scattered over the canvas with no village, no sky above
    and no tree. The Gram matrices fixed *what kinds of things* occur, and nothing about where.
    """)])
    else:
        texture = None
        _out = mo.md("*Implement `gram_matrix` and `total_variation` to synthesise the texture.*")
    _out
    return (texture,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 · Style transfer by optimisation (Gatys et al., 2015)

    Now ask for both at once. Start from the photo $p$ and change the image $x$ to minimise

    $$\mathcal L(x) = \underbrace{\lVert F^{\text{conv4\_2}}(x) - F^{\text{conv4\_2}}(p)\rVert^2}_{\text{content}}
    \;+\; w_\text{style} \cdot \tfrac15 \sum_{l} \lVert G^l(x) - G^l(a)\rVert^2 \;+\; w_\text{tv}\, \mathrm{TV}(x),$$

    with the painting $a$'s Gram matrices at `conv1_1` … `conv5_1`. One more detail from the paper: the 2×2
    pools are switched from max to **average**, which they found gives smoother gradients and nicer images. The
    ratio $w_\text{style}$ is the whole artistic choice: below, the bridge photo at three values, 200 Adam steps
    each.
    """)
    return


@app.cell
def _(M, ex, lj, mo, np, photos, plt, style_imgs, time, vgg_p):
    _ok = lj.attempt(lambda: ex.gram_matrix(np.ones((1, 2, 2, 3), np.float32)))
    if _ok.ok:
        _ws = (10, 100, 1000)
        _res, _t0 = [], time.perf_counter()
        for _w in _ws:
            _res.append(M.stylize_by_optimization(vgg_p, photos[1268], style_imgs["starry_night"][0], steps=200,
                                                  w_style=_w, gram_fn=ex.gram_matrix, tv_fn=ex.total_variation))
        _secs = (time.perf_counter() - _t0) / len(_ws)
        _fig, _ax = plt.subplots(1, 4, figsize=(10, 2.8))
        _ax[0].imshow(photos[1268])
        _ax[0].set_title("photo", fontsize=9)
        for _q, _w, (_im, _) in zip(_ax[1:], _ws, _res):
            _q.imshow(_im)
            _q.set_title(f"w_style = {_w}", fontsize=9)
        for _q in _ax:
            _q.axis("off")
        _fig.tight_layout()
        _rows = "\n".join(f"| {_w} | {h[-1][1]:.3f} | {h[-1][2]:.5f} |" for _w, (_, h) in zip(_ws, _res))
        _out = mo.vstack([_fig, mo.md(f"""
    About {_secs:.1f} s each. As the style weight grows, the strokes take over: at 10 the photo is intact with a
    painted surface; at 1000 the river becomes Van Gogh's swirling sky and small stars appear above it:

    | w_style | content loss at the end | style loss at the end |
    |---|---|---|
    {_rows}

    Both losses can't reach zero together: the photo's features and the painting's statistics disagree, and the
    weight says which to give up.
    """)])
    else:
        _out = mo.md("*Implement `gram_matrix` and `total_variation` for this section.*")
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Which optimiser?** Gatys et al. used **L-BFGS**, not Adam. With one image and one fixed loss, there is no
    noise from minibatches, and that is exactly when a quasi-Newton method shines: it remembers the last few
    steps and how the gradient changed along them, estimates the curvature from that, and takes a line search
    along a much better direction than the gradient alone. optax has it as `optax.lbfgs`. Below, the same problem
    (Starry Night, $w_\text{style}$ = 100) with each optimiser.
    """)
    return


@app.cell
def _(M, ex, lj, mo, np, photos, plt, style_imgs, time, vgg_p):
    _ok = lj.attempt(lambda: ex.gram_matrix(np.ones((1, 2, 2, 3), np.float32)))
    if _ok.ok:
        _runs = {}
        for _name, _steps in (("adam", 300), ("lbfgs", 100)):
            _t0 = time.perf_counter()
            _im, _h = M.stylize_by_optimization(vgg_p, photos[1268], style_imgs["starry_night"][0], steps=_steps,
                                                optimizer=_name, w_style=100, gram_fn=ex.gram_matrix,
                                                tv_fn=ex.total_variation, log_every=5)
            _runs[_name] = (_im, _h, time.perf_counter() - _t0)
        _fig, _ax = plt.subplots(1, 3, figsize=(10, 2.9), gridspec_kw={"width_ratios": [1.4, 1, 1]})
        for _name, (_im, _h, _s) in _runs.items():
            _tot = [c + 100 * s + 10 * t for _, c, s, t in _h]
            _ax[0].plot([r[0] for r in _h], _tot, label=f"{_name} ({_s:.1f} s)")
        _ax[0].set_yscale("log")
        _ax[0].set_xlabel("step")
        _ax[0].set_ylabel("loss")
        _ax[0].legend(fontsize=8)
        for _q, (_name, (_im, _, _)) in zip(_ax[1:], _runs.items()):
            _q.imshow(_im)
            _q.set_title(_name, fontsize=9)
            _q.axis("off")
        _fig.tight_layout()
        _fin = {k: (lambda r: r[1] + 100 * r[2] + 10 * r[3])(v[1][-1]) for k, v in _runs.items()}
        _at = {k: min((abs(r[0] - 100), r) for r in v[1])[1] for k, v in _runs.items()}
        _l100 = {k: r[1] + 100 * r[2] + 10 * r[3] for k, r in _at.items()}
        _out = mo.vstack([_fig, mo.md(f"""
    After 100 steps L-BFGS is at a loss of **{_l100['lbfgs']:.3f}** against Adam's {_l100['adam']:.3f}; Adam
    needs its full 300 steps to reach {_fin['adam']:.3f}. Per step L-BFGS costs more, because its line search
    evaluates the loss more than once ({_runs['lbfgs'][2] / 100 * 1000:.0f} ms a step against Adam's
    {_runs['adam'][2] / 300 * 1000:.0f} ms), so the fair comparison is by time: {_runs['lbfgs'][2]:.1f} s against
    {_runs['adam'][2]:.1f} s. The images look much alike. For training networks L-BFGS mostly lost to Adam,
    because a minibatch gradient is too noisy for its curvature estimate and its line search; for one fixed
    deterministic problem like this, it is still a strong choice.
    """)])
    else:
        _out = mo.md("")
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "L-BFGS (quasi-Newton optimisation)")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7 · Fast style transfer: train a network to do it (Johnson et al., 2016)

    Every picture above cost a few seconds of optimisation. Johnson, Alahi and Fei-Fei kept Gatys's loss, which
    they called a **perceptual loss** because it is measured in VGG's feature space instead of in pixels, and
    used it to train a *second* network: photo in, stylised photo out, one painting per network. Training costs
    minutes to hours once; after that, a forward pass. Their **image transformation network**: a 9×9
    convolution, two stride-2 convolutions down, five residual blocks, two upsampling steps back up, a 9×9
    convolution to RGB (`models.transformer`, 1.7 million parameters; this one upsamples by nearest-neighbour
    resize then convolution instead of transposed convolutions, which avoids checkerboard artefacts).

    One layer type in it is new: **instance normalisation** (Ulyanov, Vedaldi and Lempitsky, 2016). Batch norm
    averages each channel over the batch and the pixels; instance norm averages over one image's pixels only.
    It wipes out each photo's own contrast and brightness before the style is applied, and its paper title says
    what it did for fast stylisation: *The Missing Ingredient*.

    **Your turn:** `instance_norm(x, eps=1e-5)`.
    """)
    return


@app.cell
def _(ex, jnp, lj, mo, np):
    _x = jnp.asarray(np.random.default_rng(6).normal(3, 5, (2, 8, 8, 4)), jnp.float32)
    _a = lj.attempt(ex.instance_norm, _x)
    if _a.ok:
        _y = np.asarray(_a.value)
        _out = mo.md(f"`instance_norm` ✅: every (image, channel) now has mean within "
                     f"{np.abs(_y.mean((1, 2))).max():.1e} of 0 and standard deviation within "
                     f"{np.abs(_y.std((1, 2)) - 1).max():.1e} of 1.")
    else:
        _out = _a.view(mo)
    _out
    return


@app.cell
def _(mo, rosetta):
    rosetta.tabs(mo, "instance normalization", solves="instance_norm")
    return


@app.cell
def _(M, T, ex, jax, jnp, lj, mo, np, photos, plt, style_imgs, time, vgg_p):
    _res = M.read_json(M.RUNS / "fast" / "results.json")
    _ok = lj.attempt(ex.instance_norm, jnp.ones((1, 4, 4, 2)))
    _nets = {k: T.load_transformer(k) for k in style_imgs}
    if _res is None or any(v is None for v in _nets.values()) or _res.get("steps", 0) < 1000:
        _out = mo.callout(mo.md("The trained style networks aren't here yet: run `containers/run.sh python "
                                "modules/53-style-transfer/train.py` (about 25 minutes for all three), then "
                                "re-run this cell."), kind="info")
    elif not _ok.ok:
        _out = mo.md("*Implement `instance_norm` to run the trained networks.*")
    else:
        _ids = list(photos)
        _x = jnp.stack([jnp.asarray(photos[i]) for i in _ids])
        _outs = {}
        for _k, _p in _nets.items():
            _f = jax.jit(lambda p, x: M.transformer(p, x, norm=ex.instance_norm))
            _outs[_k] = np.asarray(_f(_p, _x))
            _ms = 1000 * M.timed(_f, _p, _x[:1])
        _fig, _ax = plt.subplots(4, 5, figsize=(10, 8.2))
        for _j, _i in enumerate(_ids):
            _ax[0, _j].imshow(photos[_i])
        for _r, (_k, _o) in enumerate(_outs.items(), start=1):
            for _j in range(len(_ids)):
                _ax[_r, _j].imshow(_o[_j])
            _ax[_r, 0].set_ylabel(_k.replace("_", " "), fontsize=9)
        for _q in _ax.ravel():
            _q.set_xticks([])
            _q.set_yticks([])
        _fig.tight_layout()
        _t0 = time.perf_counter()
        _im, _ = M.stylize_by_optimization(vgg_p, photos[_ids[0]], style_imgs["starry_night"][0], steps=300,
                                           w_style=100, gram_fn=ex.gram_matrix, tv_fn=ex.total_variation,
                                           log_every=300)
        _opt_s = time.perf_counter() - _t0
        _r = _res["styles"]
        _train = " · ".join(f"{k.replace('_', ' ')} {v['minutes']:.0f} min" for k, v in _r.items())
        _out = mo.vstack([_fig, mo.md(f"""
    Five photos through the three trained networks (none of these photos was in their training set:
    `train.py` held them out). Each network trained for {_res['steps']:,} steps of {_res['batch']} COCO photos
    ({_res['train_images']:,} photos, 256 × 256), with section 6's loss: {_train} on the RX 7600 XT. The style
    weight is 100 except for Kandinsky ({_r['composition_vii'].get('style_weight', 100):g}): at 100 that network
    ignored the photo and painted one texture everywhere, because *Composition VII*'s Gram matrices are far
    from any photo's. Section 6's optimisation started *from* the photo and couldn't wander that far; a network
    learning a single rule for every photo can. In practice the style weight is tuned per painting.

    | way of stylising one 256 × 256 photo | time |
    |---|---|
    | optimise the image (section 6, Adam, 300 steps) | {_opt_s:.1f} s |
    | one forward pass of a trained network | **{_ms:.1f} ms** |

    About **{_opt_s * 1000 / _ms:,.0f}×** faster, paid for once with training. The networks are noticeably
    less faithful than the optimisation (Hokusai's waves nearly erase the bridge): each learned one compromise
    for every photo rather than the best image for this one, and each knows exactly one painting. Huang and Belongie's **AdaIN** (2017) removed that limit:
    a single network that takes the style image as a second input and swaps each channel's mean and standard
    deviation (instance norm's two statistics) for the painting's.
    """)])
    _out
    return


@app.cell
def _(M, mo, plt):
    _res = M.read_json(M.RUNS / "fast" / "results.json")
    if _res is None or _res.get("steps", 0) < 1000:
        _out = mo.md("")
    else:
        _fig, _ax = plt.subplots(1, 2, figsize=(9, 2.8))
        for _k, _v in _res["styles"].items():
            _h = _v["history"]
            _ax[0].plot([r["step"] for r in _h], [r["content"] for r in _h], label=_k.replace("_", " "))
            _ax[1].plot([r["step"] for r in _h], [r["style"] for r in _h], label=_k.replace("_", " "))
        _ax[0].set_title("content loss (one batch of 4)", fontsize=9)
        _ax[1].set_title("style loss", fontsize=9)
        _ax[1].set_yscale("log")
        for _q in _ax:
            _q.set_xlabel("step")
            _q.legend(fontsize=8)
        _fig.tight_layout()
        _out = mo.vstack([_fig, mo.md(r"""
    Training curves from `train.py`. The style loss falls by more than an order of magnitude in the first few
    hundred steps, while the content loss first *rises*: the network starts painting before it has learned to
    keep the photo underneath. Over the rest of training it learns that, and the content loss ends below where
    the untrained network started. Each point is one batch of 4, so the curves are noisy.
    """)])
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 · Then and now

    * **Perceptual losses never left.** Measuring an image's error in a pretrained network's features instead
      of in pixels became standard wherever images are generated: super-resolution (Johnson et al.'s same paper),
      **LPIPS** (Zhang et al., 2018), a learned version of the same idea used to judge image quality, and the
      autoencoder under latent diffusion (Rombach et al., 2022; Module 33), trained with a perceptual loss plus an
      adversarial one. Text-to-image diffusion now does style by prompt, but the loss that taught its
      autoencoder to keep the details is this module's.
    * **Adversarial examples were never solved.** Adversarial training (Madry et al., 2017) buys robustness for
      small ε at a cost in clean accuracy; the attacks moved on to language models, where Zou et al.'s 2023 GCG
      attack searches token by token for suffixes that break refusal, the input-gradient idea run over a discrete
      vocabulary (their AdvBench prompts are Module 50's harmful set).
    * **Feature visualisation grew into interpretability.** The 2015–2017 pictures of what channels detect led to
      the circuits work of Modules 37 and 48, and the polysemantic channels you saw in section 4 are the problem
      sparse autoencoders (Module 47) set out to solve.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"The weights: it's VGG19 fine-tuned to the painting": "a",
                 "The image: VGG19 is frozen and the pixels are the parameters gradient descent updates": "b",
                 "Neither: the Gram matrices are computed in closed form, no gradient involved": "c"},
        label="**Check yourself:** in Gatys et al.'s style transfer, what does gradient descent change?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("No: VGG19's weights never change in sections 2–6. Section 7's fast networks are trained, "
                              "but they are separate networks, and VGG19 only scores their outputs."), kind="warn"),
        "b": mo.callout(mo.md("Right. Same `jax.grad`, with the image as the argument: saliency, FGSM, DeepDream and "
                              "style transfer all differentiate with respect to the picture."), kind="success"),
        "c": mo.callout(mo.md("The Gram matrices are computed directly, but the image that matches them is found by "
                              "gradient descent on its pixels."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(53))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Chris Olah, Alexander Mordvintsev, Ludwig Schubert, [Feature Visualization](https://distill.pub/2017/feature-visualization/)
      — Distill, 2017: why naive gradient ascent gives noise and what regularisation fixes it, with pictures.
    * Leon Gatys, Alexander Ecker, Matthias Bethge, [Image Style Transfer Using Convolutional Neural Networks](https://openaccess.thecvf.com/content_cvpr_2016/html/Gatys_Image_Style_Transfer_CVPR_2016_paper.html)
      — the CVPR 2016 version of the paper, with the layer choices and weights this module follows.
    * Dmitry Ulyanov, Andrea Vedaldi, Victor Lempitsky, [Instance Normalization: The Missing Ingredient for Fast Stylization](https://arxiv.org/abs/1607.08022)
      — a three-page paper that swapped one normalisation layer and fixed fast style transfer's quality.
    * Xun Huang, Serge Belongie, [Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868)
      — one network for every style, by swapping instance norm's statistics.
    * Chip Huyen, [Stanford CS 20: TensorFlow for Deep Learning Research](https://github.com/chiphuyen/stanford-tensorflow-tutorials)
      — the 2017–2018 course whose style-transfer assignment this module rebuilds in JAX.

    **Next:** this is the newest module; Module 00b's timeline shows where these ideas sit among the rest.
    """)
    return


if __name__ == "__main__":
    app.run()
