"""Module 11's input pipeline pieces. Grain's worker processes pickle the transforms they run, so they live in a
file the workers can import, not in a notebook cell."""
from __future__ import annotations

import grain
import numpy as np
from PIL import Image


def decode_crop(path, rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Read a JPEG, scale its shorter side to 1.15 × size, take a random size × size crop, flip it left-right
    half the time. Returns (size, size, 3) uint8: the per-example work an image dataset does on the CPU."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 1.15 * size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    a = np.asarray(im)
    top = rng.integers(0, a.shape[0] - size + 1)
    left = rng.integers(0, a.shape[1] - size + 1)
    a = a[top:top + size, left:left + size]
    return a[:, ::-1] if rng.random() < 0.5 else a


class DecodeCrop(grain.transforms.RandomMap):
    """decode_crop as a Grain transform: Grain hands it a per-example random generator derived from the seed, so
    the same seed gives the same crops whatever the number of workers."""

    def __init__(self, size: int = 128):
        self.size = size

    def random_map(self, element, rng: np.random.Generator):
        return decode_crop(element, rng, self.size)


# ---------------------------------------------------------------- a small GPU job to feed
def init_cnn(seed: int = 0, width: int = 32):
    """Three 3×3 conv layers (stride 2) and a linear head on 128 × 128 RGB: a stand-in for the GPU's share of
    an image-training step."""
    import jax

    ks = jax.random.split(jax.random.key(seed), 4)
    chans = [3, width, 2 * width, 4 * width]
    convs = [jax.random.normal(ks[i], (3, 3, chans[i], chans[i + 1])) * (2 / (9 * chans[i])) ** 0.5
             for i in range(3)]
    return {"convs": convs, "head": jax.random.normal(ks[3], (4 * width, 10)) * 0.01}


def make_step(lr: float = 1e-3):
    """jit-compiled SGD step on a uint8 batch (B, 128, 128, 3) with dummy labels: returns (params, loss)."""
    import jax
    import jax.numpy as jnp

    def loss(p, x, y):
        h = x.astype(jnp.float32) / 255
        for w in p["convs"]:
            h = jax.nn.relu(jax.lax.conv_general_dilated(h, w, (2, 2), "SAME",
                                                         dimension_numbers=("NHWC", "HWIO", "NHWC")))
        logits = h.mean((1, 2)) @ p["head"]
        return -jnp.mean(jax.nn.log_softmax(logits)[jnp.arange(len(y)), y])

    @jax.jit
    def step(p, x, y):
        v, g = jax.value_and_grad(loss)(p, x, y)
        return jax.tree.map(lambda a, b: a - lr * b, p, g), v

    return step
