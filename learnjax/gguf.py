"""Read a GGUF file's header (metadata and tensor table) in pure Python: no llama.cpp, no gguf package.

GGUF layout (github.com/ggml-org/ggml/blob/master/docs/gguf.md), all little-endian: magic "GGUF", uint32 version,
uint64 tensor count, uint64 metadata count; each metadata entry is (string key, uint32 type, value); each tensor
info is (string name, uint32 n_dims, uint64 dims[n_dims], uint32 ggml type, uint64 offset). Strings are a uint64
length plus UTF-8 bytes; arrays are uint32 element type + uint64 count + elements. Tensor data starts at the next
multiple of `general.alignment` (default 32) after the header, and each offset is relative to that start.

    from learnjax import gguf
    meta, tensors = gguf.read("model.gguf")
    tensors["blk.0.attn_q.weight"]   # {"ne": [2048, 8192], "type": "Q8_0", "offset": ..., "nbytes": ...}

`ne` is ggml's dimension order, fastest-varying first: a NumPy (rows, cols) array is ne = [cols, rows].
Used by Modules 54 (your own architecture), 55 (Qwen4's anatomy) and 56 (serving Qwen4).
"""
from __future__ import annotations

import struct
from pathlib import Path

# ggml type id -> (name, elements per block, bytes per block)  (gguf-py's GGML_QUANT_SIZES)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17),
}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def bits_per_weight(type_name: str) -> float:
    for name, block, nbytes in TYPES.values():
        if name == type_name:
            return 8 * nbytes / block
    raise KeyError(type_name)


def read(path, max_array: int = 8):
    """(metadata, tensors) from a GGUF file. Arrays longer than max_array come back as a summary string."""

    def rd(f, fmt):
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def string(f):
        return f.read(rd(f, "<Q")).decode("utf-8", "replace")

    def value(f, t):
        if t in _SCALAR:
            return rd(f, _SCALAR[t])
        if t == 8:
            return string(f)
        et, n = rd(f, "<I"), rd(f, "<Q")
        if n > max_array and et in _SCALAR:                      # skip big numeric arrays without decoding them
            fmt = _SCALAR[et]
            head = [rd(f, fmt) for _ in range(min(n, 3))]
            f.seek((n - len(head)) * struct.calcsize(fmt), 1)
            return f"[{n} × {type(head[0]).__name__}: {', '.join(map(repr, head))}, …]"
        items = [value(f, et) for _ in range(n)]
        return items if n <= max_array else f"[{n} × {type(items[0]).__name__}: {items[0]!r}, {items[1]!r}, …]"

    with open(Path(path), "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        _version, n_t, n_kv = rd(f, "<I"), rd(f, "<Q"), rd(f, "<Q")
        meta = {}
        for _ in range(n_kv):
            k = string(f)
            meta[k] = value(f, rd(f, "<I"))
        tensors = {}
        for _ in range(n_t):
            name = string(f)
            ne = [rd(f, "<Q") for _ in range(rd(f, "<I"))]
            t, off = rd(f, "<I"), rd(f, "<Q")
            tname, block, nbytes = TYPES.get(t, (str(t), 1, 0))
            n = 1
            for d in ne:
                n *= d
            tensors[name] = {"ne": ne, "type": tname, "offset": off, "nbytes": n // block * nbytes}
        align = meta.get("general.alignment", 32)
        start = -(-f.tell() // align) * align
    for v in tensors.values():
        v["offset"] += start
    return meta, tensors


def read_dump(directory):
    """{name: array} from a tensor dump written by Module 54's dump-logits (DUMP_TENSORS=<directory>).

    index.txt lists "name type ne0 ne1 ne2 ne3" per captured tensor (type f32 or i32); dims are reversed to NumPy
    order and leading 1s dropped. When a name was written twice (llama.cpp reuses some names within a layer), the
    file holds the last write, so the last index line wins.
    """
    import numpy as np

    d = Path(directory)
    last = {}
    for line in (d / "index.txt").read_text().splitlines():
        last[line.split()[0]] = line
    out = {}
    for line in last.values():
        name, ext, *ne = line.split()
        shape = [int(x) for x in ne][::-1]
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        out[name] = np.fromfile(d / f"{name}.{ext}", np.float32 if ext == "f32" else np.int32).reshape(shape)
    return out
