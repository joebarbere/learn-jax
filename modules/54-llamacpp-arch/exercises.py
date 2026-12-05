"""Module 54 exercises: the Python half of porting your own architecture to llama.cpp.

Replace each `raise NotImplementedError` with your code, then run `make test N=54`. Use NumPy only, no JAX:
convert.py imports this file inside the llama.cpp build container, which has no JAX. The lesson writes the GGUF
with your `to_gguf`, explains llama.cpp's two RoPE layouts with your `neox_to_norm_perm`, quantizes with your
`quantize_q8_0`, and checks the C++ port against the JAX model with your `compare_logits` and `first_divergence`.
"""
import numpy as np  # noqa: F401


# ---------------------------------------------------------------- 1. the layout llama.cpp expects
def to_gguf(params, cfg):
    """Map speedgpt's params (models.init's dict, as NumPy arrays) to GGUF tensor names and layouts.

    Returns {name: float32 C-contiguous ndarray}. Names (i = layer index):
        token_embd.weight, value_embd.weight      the two (vocab, d) tables, unchanged
        output_norm.weight                        params["out_norm"]
        output.weight                             params["output"], which JAX stores (d, vocab)
        blk.{i}.attn_norm.weight   blk.{i}.attn_q_norm.weight   blk.{i}.attn_k_norm.weight   blk.{i}.ffn_norm.weight
        blk.{i}.attn_q.weight  attn_k  attn_v  attn_output  ffn_up  ffn_down     from wq wk wv wo up down
    The layer weights are stacked: params["layers"]["wq"] has shape (n_layers, d, d).
    The layout rule: JAX computes x @ W with W stored (in, out). ggml's matrix multiply wants each output unit's
    weights in one contiguous row, a NumPy array of shape (out, in) (ggml lists it reversed, as ne = [in, out]).
    So every 2-D matrix is transposed; embedding tables are already one row per token, and 1-D gains copy as is.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. the last op of the graph
def softcap(x, c):
    """Logit soft-capping: c · tanh(x / c), as float32. Near zero it is the identity; no output reaches ±c."""
    raise NotImplementedError


# ---------------------------------------------------------------- 3. two RoPE layouts
def neox_to_norm_perm(hd):
    """The permutation of a head's hd dimensions that turns NEOX-layout RoPE into NORM-layout RoPE.

    NEOX (GPT-NeoX, Qwen, speedgpt) rotates dimension pairs (i, i + hd/2). NORM (the original Llama code) rotates
    adjacent pairs (2i, 2i + 1), with the same frequency for pair i. Return an int array p of length hd such that
    putting dimension p[j] of a NEOX-layout vector at position j gives the NORM layout:
        rope_norm(x[..., p]) == rope_neox(x)[..., p]
    Example, hd = 4: [0, 2, 1, 3].
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 4. Q8_0, byte for byte
def quantize_q8_0(x):
    """ggml's Q8_0: blocks of 32 floats, each stored as one float16 scale d and 32 int8 values (34 bytes).

    x: float array, size a multiple of 32. For each block: d = max|x| / 127, q = round(x / d) with halves
    rounded away from zero (C's roundf; NumPy's np.round rounds halves to even), q = 0 if d == 0. Note x is
    divided by the float32 d, before d is rounded to float16. Return a flat uint8 array: per block, the 2 bytes of
    d as little-endian float16, then the 32 bytes of q as int8.
    """
    raise NotImplementedError


def dequantize_q8_0(buf, n):
    """Undo quantize_q8_0: buf (uint8, 34 bytes per block) -> the first n floats, float32 (d · q per element)."""
    raise NotImplementedError


# ---------------------------------------------------------------- 5. where a port first goes wrong
def first_divergence(ref, test, order, rtol=1e-2):
    """The first named intermediate where test stops matching ref, or None if all match.

    ref, test: {name: array}. order: names in graph order (e.g. ["attn_norm-0", "Vcur-0", ..., "result_output"]).
    Skip names missing from either dict. A name diverges when the shapes differ, or when the relative error
    ‖test − ref‖ / ‖ref‖ (2-norms over all elements) exceeds rtol.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 6. did the port work?
def compare_logits(a, b):
    """Compare two (T, vocab) logit arrays (a = reference). Return a dict of Python floats:

    max_abs     the largest |a − b|
    top1_agree  the fraction of positions whose argmax matches
    kl          the mean over positions of KL(softmax(a) ‖ softmax(b)), in nats (compute it with log-softmax in
                float64, so it is 0 for identical inputs and never NaN)
    """
    raise NotImplementedError
