"""Module 53 reference solutions."""
import jax
import jax.numpy as jnp


def saliency(f, img, k):
    g = jax.grad(lambda x: f(x)[k])(img)
    return jnp.abs(g).max(-1).astype(jnp.float32)


def fgsm(f, img, label, eps):
    g = jax.grad(lambda x: -jax.nn.log_softmax(f(x))[label])(img)
    return jnp.clip(img + eps * jnp.sign(g), 0.0, 1.0)


def dream_step(grad, img, lr):
    return jnp.clip(img + lr * grad / (jnp.abs(grad).mean() + 1e-8), 0.0, 1.0)


def gram_matrix(f):
    n, h, w, c = f.shape
    f = f.reshape(n, h * w, c).astype(jnp.float32)
    return jnp.einsum("npc,npd->ncd", f, f) / (h * w)


def total_variation(img):
    out = jnp.float32(0.0)
    if img.shape[1] > 1:
        out = out + jnp.mean((img[:, 1:] - img[:, :-1]) ** 2)
    if img.shape[2] > 1:
        out = out + jnp.mean((img[:, :, 1:] - img[:, :, :-1]) ** 2)
    return out.astype(jnp.float32)


def instance_norm(x, eps=1e-5):
    mu = x.mean((1, 2), keepdims=True)
    return (x - mu) / jnp.sqrt(x.var((1, 2), keepdims=True) + eps)
