"""Module 56 exercises: the arithmetic of serving a model bigger than the GPU.

Replace each `raise NotImplementedError` with your code, then run `make test N=56`. Plain Python, no JAX needed.
The lesson predicts the KV cache with your `kv_cache_bytes`, VRAM use with your `vram_estimate`, the placement to
use with your `pick_n_cpu_moe`, and what speculative decoding should give with your `expected_tokens_per_pass`,
then compares each with what the server measured.
"""


# ---------------------------------------------------------------- 1. the KV cache
def kv_cache_bytes(context, n_attn_layers, n_kv_heads, head_dim, bytes_per_value):
    """Bytes of KV cache for `context` tokens: a key and a value vector per token, per KV head, per attention layer.

    Qwen4: 10 attention layers (the 30 delta-net layers keep no cache), 2 KV heads of 256, f16 (2 bytes) by default.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 2. what's on the GPU
def vram_estimate(shared_gib, expert_layer_gib, n_layers, n_cpu_moe, cache_gib, compute_gib):
    """GiB of VRAM with the routed experts of the first n_cpu_moe of n_layers layers kept in system RAM.

    Everything else is on the GPU: the shared weights, the experts of the remaining layers (expert_layer_gib each),
    the caches and the compute buffers. n_cpu_moe outside [0, n_layers] is clamped to that range.
    """
    raise NotImplementedError


# ---------------------------------------------------------------- 3. choosing the placement
def pick_n_cpu_moe(budget_gib, shared_gib, expert_layer_gib, n_layers, cache_gib, compute_gib):
    """The smallest n_cpu_moe (most expert layers on the GPU) whose vram_estimate is ≤ budget_gib, or None if even
    n_cpu_moe = n_layers doesn't fit."""
    raise NotImplementedError


# ---------------------------------------------------------------- 4. what speculative decoding can give
def expected_tokens_per_pass(alpha, k):
    """Expected tokens produced per verification pass with k drafted tokens, if each draft is accepted with
    probability alpha independently, and drafts after the first rejection are discarded (Leviathan et al. 2023).

    The pass always yields one token of its own, plus the accepted prefix of the drafts:
    1 + alpha + alpha² + … + alpha^k = (1 − alpha^(k+1)) / (1 − alpha). Return k + 1 when alpha is 1.
    """
    raise NotImplementedError
