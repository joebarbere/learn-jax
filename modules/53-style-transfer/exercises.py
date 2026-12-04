"""Module 53 exercises: freeze the network, change the picture.

Replace each `raise NotImplementedError` with your code, then run `make test N=53`. Every function here takes a
gradient with respect to an *image* (or works on the features that gradient flows through). The lesson draws
saliency maps with your `saliency`, fools VGG19 with your `fgsm`, dreams with your `dream_step`, transfers style
with your `gram_matrix` and `total_variation`, and runs the fast style networks with your `instance_norm`.

Images are float arrays in [0, 1], channels last: (H, W, 3) for one image, (N, H, W, C) for a batch.
"""
import jax  # noqa: F401  (for your code)
import jax.numpy as jnp  # noqa: F401


# ---------------------------------------------------------------- 1. which pixels matter
def saliency(f, img, k):
    """Simonyan et al.'s saliency map: how much each pixel can move class k's score.

    f: a function from one image (H, W, 3) to class scores (K,). img: (H, W, 3). k: a class index.
    Take the gradient of f(img)[k] with respect to img, its absolute value, and the maximum over the 3 colour
    channels. Return (H, W) float32.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. the same gradient, used to fool
def fgsm(f, img, label, eps):
    """Goodfellow et al.'s fast gradient sign method: one step that makes the true label less likely.

    f: one image (H, W, 3) -> logits (K,). label: the true class. Compute the gradient of the cross-entropy loss
    −log softmax(f(img))[label] with respect to img, move every pixel by eps in the direction of that gradient's
    sign, and clip to [0, 1]. Return the new image (H, W, 3). No pixel changes by more than eps.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 3. dreaming
def dream_step(grad, img, lr):
    """One DeepDream step: gradient *ascent* with the gradient rescaled to a fixed average size.

    grad, img: same shape. Return img + lr · grad / (mean |grad| + 1e-8), clipped to [0, 1]. Dividing by the mean
    absolute gradient makes every step about lr per pixel, however large the raw gradient is at this layer.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 4. style as statistics
def gram_matrix(f):
    """The Gram matrix of a layer's features: which channels fire together, regardless of where.

    f: (N, H, W, C). For each image, reshape to (H·W, C) and return Fᵀ F / (H·W): (N, C, C) float32. Entry (c, d)
    is the average over positions of channel c times channel d.
    """
    raise NotImplementedError


def total_variation(img):
    """How jagged an image is: mean squared difference between neighbouring pixels.

    img: (N, H, W, C). Return mean((img[:, 1:] − img[:, :-1])²) + mean((img[:, :, 1:] − img[:, :, :-1])²), a
    float32 scalar. A direction with no neighbours (H = 1 or W = 1) contributes 0, not NaN.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 5. the fast network's normalisation
def instance_norm(x, eps=1e-5):
    """Ulyanov et al.'s instance normalisation: normalise each image's each channel over its own pixels.

    x: (N, H, W, C). Subtract the mean over H and W, divide by sqrt(variance over H and W + eps), separately for
    every image and channel (unlike batch norm, nothing is shared across the batch). Return (N, H, W, C).
    """
    raise NotImplementedError
