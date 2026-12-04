"""Module 53 models: VGG19 in plain JAX (torchvision's ImageNet weights), images in and out, and the optimisers that
change an image instead of a network: feature visualisation, DeepDream, adversarial examples, Gatys et al.'s style
transfer and Johnson et al.'s feed-forward version.

Layout: images are NHWC float32 in [0, 1] everywhere outside the network; `vgg` normalises them with ImageNet's mean
and standard deviation itself, so every gradient in this module is a gradient with respect to the picture you see.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image

from learnjax.data import coco_val2017, imagenet_classes, paintings

RUNS = Path("/course/runs/53-style-transfer")
VGG_REPO, VGG_REV = "timm/vgg19.tv_in1k", "6ee3e2c532177d3b28c99c0eb12b069f160879c7"   # BSD-3-Clause
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# VGG19's 16 convolutions in 5 blocks; a 2×2 pool closes each block
BLOCKS = [2, 2, 4, 4, 4]
CONV_NAMES = [f"conv{b + 1}_{i + 1}" for b, n in enumerate(BLOCKS) for i in range(n)]
TORCH_IDX = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]   # features.<k> in torchvision's VGG19

# Gatys et al. 2016 (the CVPR version): content from conv4_2, style from the first layer of every block
CONTENT_LAYERS = ("conv4_2",)
STYLE_LAYERS = ("conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1")


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------- the network
def load_vgg19(head: bool = True):
    """VGG19's weights as a pytree: {"conv": [(w HWIO, b), …16], "fc": [(w, b), …3]} (fc only if head=True).

    The fully connected layers are 500 MB of the 575; feature extraction doesn't need them."""
    from huggingface_hub import hf_hub_download
    from safetensors.numpy import load_file

    try:
        path = hf_hub_download(VGG_REPO, "model.safetensors", revision=VGG_REV, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        path = hf_hub_download(VGG_REPO, "model.safetensors", revision=VGG_REV)
    w = load_file(path)
    conv = [(jnp.asarray(w[f"features.{k}.weight"].transpose(2, 3, 1, 0)), jnp.asarray(w[f"features.{k}.bias"]))
            for k in TORCH_IDX]
    params = {"conv": conv}
    if head:
        fc1 = w["pre_logits.fc1.weight"]                              # (4096, 512, 7, 7): a 7×7 conv = a dense layer
        fc1 = fc1.transpose(2, 3, 1, 0).reshape(-1, 4096)             # rows in NHWC flatten order (h, w, c)
        params["fc"] = [(jnp.asarray(fc1), jnp.asarray(w["pre_logits.fc1.bias"])),
                        (jnp.asarray(w["pre_logits.fc2.weight"][:, :, 0, 0].T), jnp.asarray(w["pre_logits.fc2.bias"])),
                        (jnp.asarray(w["head.fc.weight"].T), jnp.asarray(w["head.fc.bias"]))]
    return params


def conv3x3(x, w, b):
    return jax.lax.conv_general_dilated(x, w.astype(x.dtype), (1, 1), "SAME",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC")) + b.astype(x.dtype)


def pool2(x, kind="max"):
    if kind == "avg":
        n, h, w, c = x.shape
        return x.reshape(n, h // 2, 2, w // 2, 2, c).mean((2, 4))
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")


def normalize(img):
    return (img - MEAN) / STD


def vgg(params, img, upto: str | None = None, pool="max", dtype=jnp.float32):
    """Run VGG19's convolutions on img (N, H, W, 3) in [0, 1]. Returns {layer name: activation after its ReLU}
    for every conv layer up to and including `upto` (all 16 if None)."""
    x = normalize(img).astype(dtype)
    out, k = {}, 0
    for nb, n in enumerate(BLOCKS):
        if nb:
            x = pool2(x, pool)
        for _ in range(n):
            x = jax.nn.relu(conv3x3(x, *params["conv"][k]))
            out[CONV_NAMES[k]] = x
            if CONV_NAMES[k] == upto:
                return out
            k += 1
    return out


def logits(params, img):
    """ImageNet logits for img (N, 224, 224, 3) in [0, 1] (other sizes: the 7×7 grid before the head is pooled to
    7×7 first, as torchvision does)."""
    x = pool2(vgg(params, img)["conv5_4"])                          # (N, 7, 7, 512) at 224 × 224
    if x.shape[1:3] != (7, 7):
        x = jax.image.resize(x, (x.shape[0], 7, 7, x.shape[3]), "linear")
    x = x.reshape(x.shape[0], -1)
    (w1, b1), (w2, b2), (w3, b3) = params["fc"]
    x = jax.nn.relu(x @ w1 + b1)
    x = jax.nn.relu(x @ w2 + b2)
    return x @ w3 + b3


# ---------------------------------------------------------------- images
def load_image(path, size: int, square: bool = False):
    """A JPEG as float32 (H, W, 3) in [0, 1], the shorter side resized to `size` (and centre-cropped to a square
    if square=True). Sides are rounded to multiples of 16 so four 2×2 pools divide evenly."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    w, h = max(16, round(w * s / 16) * 16), max(16, round(h * s / 16) * 16)
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255
    if square:
        t, left = (h - size) // 2, (w - size) // 2
        a = a[t:t + size, left:left + size]
    return a


def show(img):
    return np.clip(np.asarray(img, np.float32), 0, 1)


STYLE_CROP = {"starry_night": 0.04}      # this scan includes the frame: trim 4% from every side


def styles(size: int = 256):
    """{name: (image (H, W, 3) in [0, 1], credit)} for the three paintings, shorter side `size`."""
    out = {}
    for k, v in paintings().items():
        im = Image.open(v["path"]).convert("RGB")
        c = STYLE_CROP.get(k, 0.0)
        if c:
            w, h = im.size
            im = im.crop((round(c * w), round(c * h), round((1 - c) * w), round((1 - c) * h)))
        tmp = RUNS / "_crop" / f"{k}.png"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        im.save(tmp)
        out[k] = (load_image(tmp, size), v["credit"])
    return out


# Hand-picked COCO val2017 photos (by image id) for the content images
CONTENT_IDS = (139, 632, 785, 1000, 1268)


def content_images(size: int = 256, ids=CONTENT_IDS, square=True):
    coco = coco_val2017()
    names = dict(coco["images"])
    return {i: load_image(coco["image_dir"] / names[i], size, square=square) for i in ids}


def classes():
    return imagenet_classes()


# ---------------------------------------------------------------- timing
def timed(fn, *args, reps=5):
    """Median seconds of fn(*args) after one warm-up call (block_until_ready on the result)."""
    jax.block_until_ready(fn(*args))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


# ---------------------------------------------------------------- reference versions of the exercises
def gram(f):
    """(N, H, W, C) -> (N, C, C) Gram matrices, divided by H·W."""
    n, h, w, c = f.shape
    f = f.reshape(n, h * w, c).astype(jnp.float32)
    return jnp.einsum("npc,npd->ncd", f, f) / (h * w)


def total_variation(img):
    """Mean squared difference between neighbouring pixels, down and across (0 for a direction with none)."""
    out = jnp.float32(0.0)
    if img.shape[1] > 1:
        out = out + jnp.mean((img[:, 1:] - img[:, :-1]) ** 2)
    if img.shape[2] > 1:
        out = out + jnp.mean((img[:, :, 1:] - img[:, :, :-1]) ** 2)
    return out


def instance_norm(x, eps=1e-5):
    mu = x.mean((1, 2), keepdims=True)
    var = x.var((1, 2), keepdims=True)
    return (x - mu) / jnp.sqrt(var + eps)


# ---------------------------------------------------------------- style transfer by optimisation (Gatys et al.)
def style_targets(params, style_img, gram_fn=gram, layers=STYLE_LAYERS, pool="avg"):
    feats = vgg(params, style_img[None], upto=layers[-1], pool=pool)
    return {k: gram_fn(feats[k]) for k in layers}


def style_content_loss(params, img, content_feats, style_grams, w_content=1.0, w_style=1e4, w_tv=10.0,
                       gram_fn=gram, tv_fn=total_variation, pool="avg"):
    """Gatys et al.'s loss for img (N, H, W, 3): content (feature MSE at CONTENT_LAYERS) + style (Gram MSE averaged
    over STYLE_LAYERS) + total variation. Returns (total, parts dict)."""
    feats = vgg(params, img, upto="conv5_1", pool=pool)
    lc = sum(jnp.mean((feats[k] - content_feats[k]) ** 2) for k in CONTENT_LAYERS)
    ls = sum(jnp.mean((gram_fn(feats[k]) - style_grams[k]) ** 2) for k in STYLE_LAYERS) / len(STYLE_LAYERS)
    ltv = tv_fn(img)
    total = w_content * lc + w_style * ls + w_tv * ltv
    return total, {"content": lc, "style": ls, "tv": ltv}


def stylize_by_optimization(params, content, style, steps=300, lr=0.02, w_content=1.0, w_style=1e4, w_tv=10.0,
                            init="content", optimizer="adam", gram_fn=gram, tv_fn=total_variation, seed=0,
                            log_every=10):
    """Optimise an image (H, W, 3) towards content's features and style's Gram matrices. Returns (image, history
    of (step, total, content, style, tv)). init: "content" or "noise". optimizer: "adam" or "lbfgs"."""
    sg = style_targets(params, jnp.asarray(style), gram_fn)
    cf = {k: v for k, v in vgg(params, jnp.asarray(content)[None], upto="conv4_2", pool="avg").items()
          if k in CONTENT_LAYERS}
    x0 = (jnp.asarray(content)[None] if init == "content" else
          jax.random.uniform(jax.random.key(seed), (1, *content.shape), minval=0.3, maxval=0.7))

    def loss(x):
        return style_content_loss(params, x, cf, sg, w_content, w_style, w_tv, gram_fn, tv_fn)

    if optimizer == "lbfgs":
        opt = optax.lbfgs()
        vg = optax.value_and_grad_from_state(lambda x: loss(x)[0])

        @jax.jit
        def step(x, st):
            v, g = vg(x, state=st)
            u, st = opt.update(g, st, x, value=v, grad=g, value_fn=lambda x: loss(x)[0])
            return jnp.clip(optax.apply_updates(x, u), 0, 1), st, v
    else:
        opt = optax.adam(lr)

        @jax.jit
        def step(x, st):
            v, g = jax.value_and_grad(lambda x: loss(x)[0])(x)
            u, st = opt.update(g, st, x)
            return jnp.clip(optax.apply_updates(x, u), 0, 1), st, v

    parts = jax.jit(lambda x: loss(x)[1])
    x, st, hist = x0, opt.init(x0), []
    for i in range(steps + 1):
        if i % log_every == 0 or i == steps:
            p = parts(x)
            hist.append((i, *(float(p[k]) for k in ("content", "style", "tv"))))
        if i < steps:
            x, st, _ = step(x, st)
    return np.asarray(x[0]), hist


# ---------------------------------------------------------------- DeepDream and feature visualisation
def dream(params, img, layer="conv4_2", steps=20, lr=0.01, octaves=3, scale=1.4, jitter=16, seed=0,
          channel=None, step_fn=None):
    """Gradient ascent on the image to make `layer`'s activations larger (all of them, or one channel), with
    random shifts (jitter) and coarse-to-fine octaves. step_fn(grad, img, lr) -> img defaults to a normalised
    gradient step."""
    step_fn = step_fn or (lambda g, x, lr: x + lr * g / (jnp.abs(g).mean() + 1e-8))

    def objective(x):
        a = vgg(params, x, upto=layer)[layer]
        a = a if channel is None else a[..., channel]
        return jnp.mean(a ** 2) if channel is None else jnp.mean(a)

    grad = jax.jit(jax.grad(objective))
    key = jax.random.key(seed)
    base = jnp.asarray(img)[None]
    h, w = base.shape[1:3]
    sizes = [(max(32, int(h / scale ** o)), max(32, int(w / scale ** o))) for o in reversed(range(octaves))]
    x = jax.image.resize(base, (1, *sizes[0], 3), "linear")
    for oi, (sh, sw) in enumerate(sizes):
        if oi:
            detail = x - jax.image.resize(jax.image.resize(base, (1, *sizes[oi - 1], 3), "linear"),
                                          x.shape, "linear")
            x = jax.image.resize(base, (1, sh, sw, 3), "linear") + jax.image.resize(detail, (1, sh, sw, 3), "linear")
        for _ in range(steps):
            key, k = jax.random.split(key)
            dy, dx = (int(v) for v in jax.random.randint(k, (2,), -jitter, jitter + 1))
            xs = jnp.roll(x, (dy, dx), (1, 2))
            g = grad(xs)
            x = jnp.clip(jnp.roll(step_fn(g, xs, lr), (-dy, -dx), (1, 2)), 0, 1)
    return np.asarray(x[0])


# ---------------------------------------------------------------- adversarial examples
def fgsm_ref(logit_fn, img, label, eps):
    def ce(x):
        return -jax.nn.log_softmax(logit_fn(x[None])[0])[label]
    return jnp.clip(img + eps * jnp.sign(jax.grad(ce)(img)), 0, 1)


# ---------------------------------------------------------------- fast style transfer (Johnson et al. 2016)
def _conv_init(key, k, cin, cout):
    return (jax.random.normal(key, (k, k, cin, cout)) * np.sqrt(2 / (k * k * cin)), jnp.zeros(cout))


def init_transformer(key, width=32, n_res=5):
    """Johnson et al.'s image transformation network, narrower (width 32 instead of 32/64/128 → here 32/64/128
    scaled by width/32): 9×9 conv, two stride-2 convs, n_res residual blocks, two upsampling convs, 9×9 conv."""
    w1, w2, w3 = width, 2 * width, 4 * width
    ks = iter(jax.random.split(key, 6 + 2 * n_res))
    return {"c1": _conv_init(next(ks), 9, 3, w1), "c2": _conv_init(next(ks), 3, w1, w2),
            "c3": _conv_init(next(ks), 3, w2, w3),
            "res": [(_conv_init(next(ks), 3, w3, w3), _conv_init(next(ks), 3, w3, w3)) for _ in range(n_res)],
            "u1": _conv_init(next(ks), 3, w3, w2), "u2": _conv_init(next(ks), 3, w2, w1),
            "out": _conv_init(next(ks), 9, w1, 3)}


def _conv(x, wb, stride=1):
    w, b = wb
    k = w.shape[0]
    x = jnp.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2), (0, 0)), mode="reflect")
    return jax.lax.conv_general_dilated(x, w, (stride, stride), "VALID",
                                        dimension_numbers=("NHWC", "HWIO", "NHWC")) + b


def transformer(p, img, norm=instance_norm):
    """img (N, H, W, 3) in [0, 1] -> stylised (N, H, W, 3) in [0, 1]. H, W multiples of 4."""
    x = jax.nn.relu(norm(_conv(img, p["c1"])))
    x = jax.nn.relu(norm(_conv(x, p["c2"], 2)))
    x = jax.nn.relu(norm(_conv(x, p["c3"], 2)))
    for a, b in p["res"]:
        x = x + norm(_conv(jax.nn.relu(norm(_conv(x, a))), b))
    for u in ("u1", "u2"):
        n, h, w, c = x.shape
        x = jax.image.resize(x, (n, 2 * h, 2 * w, c), "nearest")       # upsample then conv: no checkerboard
        x = jax.nn.relu(norm(_conv(x, p[u])))
    return jax.nn.sigmoid(_conv(x, p["out"]))
