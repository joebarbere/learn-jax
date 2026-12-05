"""Module 56 reference solutions."""


def kv_cache_bytes(context, n_attn_layers, n_kv_heads, head_dim, bytes_per_value):
    return 2 * context * n_attn_layers * n_kv_heads * head_dim * bytes_per_value


def vram_estimate(shared_gib, expert_layer_gib, n_layers, n_cpu_moe, cache_gib, compute_gib):
    on_gpu = n_layers - min(max(n_cpu_moe, 0), n_layers)
    return shared_gib + on_gpu * expert_layer_gib + cache_gib + compute_gib


def pick_n_cpu_moe(budget_gib, shared_gib, expert_layer_gib, n_layers, cache_gib, compute_gib):
    for n in range(n_layers + 1):
        if vram_estimate(shared_gib, expert_layer_gib, n_layers, n, cache_gib, compute_gib) <= budget_gib:
            return n
    return None


def expected_tokens_per_pass(alpha, k):
    if alpha >= 1.0:
        return float(k + 1)
    return (1 - alpha ** (k + 1)) / (1 - alpha)
