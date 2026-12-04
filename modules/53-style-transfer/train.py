"""Module 53's long run: Johnson et al.'s fast style transfer, one network per painting (~25 min for all three).

    containers/run.sh python modules/53-style-transfer/train.py            # all three paintings
    containers/run.sh python modules/53-style-transfer/train.py --smoke    # 20 steps each, to check it runs

GPU jobs: wrap in `flock /tmp/learn-jax-gpu.lock` (one GPU job at a time).

Each network trains on COCO val2017's photos (minus the lesson's five content images), centre-cropped to 256 × 256,
with the same loss as section 6's optimisation (style weight 100, 20 for Kandinsky): VGG19 content at conv4_2,
Gram matrices at conv1_1 … conv5_1, total variation. Writes /course/runs/53-style-transfer/fast/<painting>.npz (weights), samples.npz (the lesson's five
photos through each network) and results.json (losses, training time, milliseconds per image).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).parent))
import models as M

SIZE, BATCH, STEPS, LR = 256, 4, 4000, 1e-3
W_CONTENT, W_STYLE, W_TV = 1.0, 100.0, 10.0
# Kandinsky's canvas has far stronger style statistics: at 100 its network ignored the photo and painted one
# texture everywhere (content loss 0.86 -> 1.10). In practice the style weight is tuned per painting.
STYLE_WEIGHT = {"composition_vii": 20.0}


def coco_array(size=SIZE):
    """Every COCO val2017 photo except the lesson's, centre-cropped to size × size, as uint8 (cached as .npy)."""
    cache = M.RUNS / "fast" / f"coco{size}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    from learnjax.data import coco_val2017

    coco = coco_val2017()
    keep = [(i, f) for i, f in coco["images"] if i not in M.CONTENT_IDS]
    arr = np.lib.format.open_memmap(cache.with_suffix(".tmp.npy"), "w+", np.uint8, (len(keep), size, size, 3))
    for j, (_, f) in enumerate(keep):
        arr[j] = np.round(M.load_image(coco["image_dir"] / f, size, square=True) * 255).astype(np.uint8)
    arr.flush()
    cache.with_suffix(".tmp.npy").rename(cache)
    return np.load(cache, mmap_mode="r")


def train_one(vgg_p, style, data, steps, seed=0, log_every=100, w_style=W_STYLE):
    sg = M.style_targets(vgg_p, jnp.asarray(style))
    tp = M.init_transformer(jax.random.key(seed))
    sched = optax.cosine_decay_schedule(LR, steps, 0.1)
    opt = optax.adam(sched)
    st = opt.init(tp)

    def loss(tp, batch):
        y = M.transformer(tp, batch)
        cf = M.vgg(vgg_p, batch, upto="conv4_2", pool="avg")
        return M.style_content_loss(vgg_p, y, cf, sg, W_CONTENT, w_style, W_TV)

    @jax.jit
    def step(tp, st, batch):
        (v, parts), g = jax.value_and_grad(loss, has_aux=True)(tp, batch)
        u, st = opt.update(g, st, tp)
        return optax.apply_updates(tp, u), st, v, parts

    rng = np.random.default_rng(seed)
    hist, t0 = [], time.time()
    for i in range(steps):
        idx = np.sort(rng.choice(len(data), BATCH, replace=False))
        batch = jnp.asarray(data[idx], jnp.float32) / 255
        tp, st, v, parts = step(tp, st, batch)
        if i % log_every == 0 or i == steps - 1:
            row = {"step": i, "loss": float(v), **{k: float(x) for k, x in parts.items()},
                   "min": round((time.time() - t0) / 60, 2)}
            hist.append(row)
            print(json.dumps(row), flush=True)
    return tp, hist, time.time() - t0


def main(smoke=False, only=None):
    out = M.RUNS / "fast"
    out.mkdir(parents=True, exist_ok=True)
    steps = 20 if smoke else STEPS
    vgg_p = M.load_vgg19(head=False)
    data = coco_array()
    styles = M.styles(SIZE)
    contents = M.content_images(SIZE)
    x = jnp.stack(list(contents.values()))
    old = M.read_json(out / "results.json") if only else None
    res = old or {"size": SIZE, "batch": BATCH, "steps": steps, "train_images": len(data),
                  "weights": {"content": W_CONTENT, "style": W_STYLE, "tv": W_TV}, "styles": {}}
    old_samples = dict(np.load(out / "samples.npz")) if only and (out / "samples.npz").exists() else {}
    samples = {k: v for k, v in old_samples.items() if k != "ids"}
    for name, (style, credit) in styles.items():
        if only and name != only:
            continue
        w_style = STYLE_WEIGHT.get(name, W_STYLE)
        print(f"== {name} (style weight {w_style:g})", flush=True)
        tp, hist, secs = train_one(vgg_p, style, data, steps, w_style=w_style)
        leaves, _ = jax.tree.flatten(tp)
        np.savez(out / f"{name}.npz", *[np.asarray(a) for a in leaves])
        f = jax.jit(M.transformer)
        samples[name] = np.asarray(f(tp, x))
        ms = 1000 * M.timed(f, tp, x[:1])
        res["styles"][name] = {"credit": credit, "style_weight": w_style, "minutes": round(secs / 60, 2),
                               "ms_per_image": ms, "history": hist}
        (out / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "samples.npz", ids=np.array(list(contents)), **samples)


def load_transformer(name):
    """The trained network for one painting, or None if train.py hasn't run."""
    f = M.RUNS / "fast" / f"{name}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    treedef = jax.tree.structure(M.init_transformer(jax.random.key(0)))
    return jax.tree.unflatten(treedef, [jnp.asarray(z[f"arr_{i}"]) for i in range(len(z.files))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", help="retrain one painting, keeping the others' results")
    a = ap.parse_args()
    main(a.smoke, a.only)
