"""Module 57 reference solutions."""
import numpy as np


def bits_per_weight(tensors, select=None):
    n = b = 0
    for name, t in tensors.items():
        if select is not None and not select(name):
            continue
        n += int(np.prod(t["ne"]))
        b += t["nbytes"]
    return 8 * b / n if n else 0.0


def type_shares(tensors, role):
    out = {}
    for name, t in tensors.items():
        r = role(name)
        out.setdefault(r, {})
        out[r][t["type"]] = out[r].get(t["type"], 0) + int(np.prod(t["ne"]))
    for r, d in out.items():
        tot = sum(d.values())
        out[r] = {k: v / tot for k, v in d.items()}
    return out


def qlora_static_gib(n_base, base_bits, n_lora):
    return (n_base * base_bits / 8 + n_lora * 16) / 2**30
