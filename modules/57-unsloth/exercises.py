"""Module 57 exercises: what Unsloth's quantized files and fine-tunes cost, in bits and bytes.

Replace each `raise NotImplementedError` with your code, then run `make test N=57`. NumPy only. The lesson
measures Unsloth's "dynamic" Qwen4 file (Module 55's) with your `bits_per_weight` and `type_shares`, and checks
your `qlora_static_gib` against the QLoRA runs' measured peak memory.
"""
import numpy as np  # noqa: F401


# ---------------------------------------------------------------- 1. average precision
def bits_per_weight(tensors, select=None):
    """Average bits per weight over the tensors whose name passes `select` (all of them if select is None).

    tensors: {name: {"ne": [dims], "type": str, "nbytes": int}} (learnjax.gguf.read's tensor table).
    Total bits stored (8 · nbytes, summed) divided by total weights (the product of ne, summed). Return a float,
    0.0 if nothing is selected.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. which tensors got which type
def type_shares(tensors, role):
    """{role: {type: share}}: for each role (role(name) names it), the fraction of its *weights* (not tensors)
    stored in each type. Each role's shares sum to 1."""
    raise NotImplementedError


# ---------------------------------------------------------------- 3. QLoRA's fixed memory
def qlora_static_gib(n_base, base_bits, n_lora):
    """GiB that a QLoRA run holds before any activations: the frozen base weights at base_bits per weight, plus
    16 bytes per trainable LoRA weight (its float32 value, its float32 gradient, and AdamW's two float32 moments).
    """
    raise NotImplementedError
