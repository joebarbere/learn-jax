"""Make a looped Qwen4-35B-A3B by copying layers inside the GGUF file: no change to llama.cpp.

    containers/llamacpp-dev.sh python3 modules/61-looped-models/loop_gguf.py --start 20 --stop 24 --passes 2
    containers/llamacpp-dev.sh python3 modules/61-looped-models/loop_gguf.py --start 20 --stop 24 --passes 2 --alpha 0.5
    containers/llamacpp-dev.sh python3 modules/61-looped-models/loop_gguf.py --remove NAME

Layers start..stop-1 run `passes` times: the new file lists them once per pass (blk.0 … blk.23, then blk.20 … blk.23
again as blk.24 … blk.27, then the old blk.24 … blk.39 as blk.28 … blk.43, then the MTP block). llama.cpp reads each
layer's kind from per-layer arrays in the metadata (`attention.recurrent_layers`, `attention.compress_ratios`) and
the engram's layer from `ple.layers`, so remapping those arrays is all the "architecture change" there is. Each copy
gets its own KV cache and DeltaNet state, as a looped model needs (separate caches per pass are what Shokou1's
llama.cpp patch adds; a file copy gets them for free, at the cost of storing the copied weights twice).

--alpha scales what each *extra* pass writes into the residual streams: the four matrices whose output is added
(attn_output or ssm_out, ffn_down_exps, ffn_down_shexp) are multiplied by alpha. Qwen4 adds a block's output y as
X_s += 2·σ(inject_s)·y, which is linear in y, so this scales the pass's whole contribution exactly. For the
quantized types here it is exact or nearly: every block stores its values as an fp16 scale times small integers, so
scaling the fp16 scale (and Q4_K/Q5_K's fp16 minimum) by 0.5 scales every value by 0.5, exactly unless the scale is
an fp16 subnormal (true of almost every Q6_K scale here), where halving can round its last bit: about 0.1% of the
tensor's largest value in a sample, far below the quantization error already in the file. check_scaling measures it.

The second split (the 11.5 GB engram table) is hard-linked, not copied. Output: /cache/gguf/qwen4/looped/NAME/,
about 2.3 GB larger than the original first split per extra pass of a 4-layer block (each layer is ~0.56 GB).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "/cache/llama.cpp/b12973/gguf-py")
import gguf
import numpy as np

SRC = Path("/cache/gguf/qwen4/UD-Q4_K_XL")
PART1 = SRC / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
PART2 = SRC / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
OUT = Path("/cache/gguf/qwen4/looped")
ARCH = "qwen4exp"
WRITERS = ("attn_output", "ssm_out", "ffn_down_exps", "ffn_down_shexp")
# byte offsets of the fp16 scales inside one block, and the block size, per quantization type
SCALES = {"Q8_0": ((0,), 34), "Q4_K": ((0, 2), 144), "Q5_K": ((0, 2), 176), "Q6_K": ((208,), 210)}


def schedule(n_trunk: int, start: int, stop: int, passes: int) -> list[int]:
    """Source layer for each layer of the looped trunk (same as the exercise `layer_schedule`)."""
    return list(range(stop)) + list(range(start, stop)) * (passes - 1) + list(range(stop, n_trunk))


def scale_blocks(raw: np.ndarray, qtype: str, alpha: float) -> np.ndarray:
    """A copy of a quantized tensor's bytes with every block's fp16 scale(s) multiplied by alpha."""
    if qtype in ("F32", "BF16", "F16"):
        if qtype == "BF16":    # bf16 = the top half of a float32
            f = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32) * np.float32(alpha)
            return (f.view(np.uint32) >> 16).astype(np.uint16).view(raw.dtype).reshape(raw.shape)
        return (raw.astype(np.float32) * alpha).astype(raw.dtype)
    offs, size = SCALES[qtype]
    b = raw.reshape(-1).view(np.uint8).reshape(-1, size).copy()
    for o in offs:
        d = b[:, o:o + 2].copy().view(np.float16)
        b[:, o:o + 2] = (d.astype(np.float32) * alpha).astype(np.float16).view(np.uint8)
    return b.reshape(-1).view(raw.dtype).reshape(raw.shape)


def check_scaling(t, alpha: float):
    """Dequantize a slice before and after and confirm every value scaled by exactly alpha."""
    raw = np.asarray(t.data)
    n = raw.reshape(-1).view(np.uint8).size
    _, size = SCALES.get(t.tensor_type.name, (None, 1))
    k = (min(n, 64 * size) // size) * size
    sl = raw.reshape(-1).view(np.uint8)[:k]
    a = gguf.quants.dequantize(sl, t.tensor_type)
    b = gguf.quants.dequantize(scale_blocks(sl, t.tensor_type.name, alpha), t.tensor_type)
    # exact when the fp16 scale is a normal number; a subnormal one (|d| < 6.1e-5: almost every Q6_K scale here)
    # can lose its last bit when halved, a change far below the quantization step itself
    err = float(np.max(np.abs(b - alpha * a)) / max(float(np.max(np.abs(a))), 1e-12))
    assert err <= 1e-2, (t.name, err)          # a wrong byte offset would give errors near 1
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=20)
    ap.add_argument("--stop", type=int, default=24)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--name")
    ap.add_argument("--remove", metavar="NAME")
    a = ap.parse_args()
    if a.remove:
        shutil.rmtree(OUT / a.remove)
        print("removed", OUT / a.remove)
        return
    name = a.name or f"loop{a.start}-{a.stop}x{a.passes}" + (f"-a{a.alpha:g}" if a.alpha != 1 else "")
    r = gguf.GGUFReader(PART1)
    n_all = int(r.fields[f"{ARCH}.block_count"].contents())
    n_mtp = int(r.fields[f"{ARCH}.nextn_predict_layers"].contents())
    n_trunk = n_all - n_mtp
    ple = list(r.fields[f"{ARCH}.ple.layers"].contents())
    assert 0 <= a.start < a.stop <= n_trunk and a.passes >= 1
    assert not any(a.start <= p < a.stop for p in ple), "the engram layer can't be looped (one set of hash constants)"
    src = schedule(n_trunk, a.start, a.stop, a.passes) + list(range(n_trunk, n_all))     # MTP block(s) last
    extra = [i for i in range(len(src)) if i >= a.stop and i < a.stop + (a.passes - 1) * (a.stop - a.start)]
    new_of = {}                                         # first new index of each source layer (for ple.layers)
    for i, s in enumerate(src):
        new_of.setdefault(s, i)

    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    out1 = d / f"Qwen4-35B-A3B-{name}-UD-Q4_K_XL-00001-of-00002.gguf"
    by_layer: dict[int, list] = {}
    other = []
    for t in r.tensors:
        if t.name.startswith("blk."):
            by_layer.setdefault(int(t.name.split(".")[1]), []).append(t)
        else:
            other.append(t)
    plan = [(t.name, t, None) for t in other]
    for i, s in enumerate(src):
        for t in by_layer[s]:
            nm = f"blk.{i}." + t.name.split(".", 2)[2]
            scale = a.alpha if (i in extra and nm.split(".")[2] in WRITERS) else None
            plan.append((nm, t, scale))
    n_tensors_split2 = 1

    w = gguf.GGUFWriter(out1, ARCH, endianess=r.endianess)
    edits = {
        f"{ARCH}.block_count": len(src),
        f"{ARCH}.attention.recurrent_layers": [bool(r.fields[f"{ARCH}.attention.recurrent_layers"].contents()[s])
                                               for s in src],
        f"{ARCH}.attention.compress_ratios": [int(r.fields[f"{ARCH}.attention.compress_ratios"].contents()[s])
                                              for s in src],
        f"{ARCH}.ple.layers": [new_of[p] for p in ple],
        "split.tensors.count": len(plan) + n_tensors_split2,
        "general.name": f"Qwen4-35B-A3B {name}",
    }
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        st = f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, edits.get(f.name, f.contents()), vt, sub_type=st)
    w.add_key_value("loop.schedule", src, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)
    w.add_key_value("loop.extra_pass_alpha", float(a.alpha), gguf.GGUFValueType.FLOAT32)

    checked = {}
    datas = []
    for nm, t, scale in plan:
        data = t.data
        if scale is not None and scale != 1.0:
            if t.tensor_type.name not in checked and t.tensor_type.name in SCALES:
                checked[t.tensor_type.name] = check_scaling(t, scale)
            data = scale_blocks(np.asarray(t.data), t.tensor_type.name, scale)
        datas.append(data)
        w.add_tensor_info(nm, data.shape, data.dtype, data.nbytes, t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    total = 0
    for data in datas:
        w.write_tensor_data(data, tensor_endianess=r.endianess)
        total += data.nbytes
    w.close()
    out2 = d / f"Qwen4-35B-A3B-{name}-UD-Q4_K_XL-00002-of-00002.gguf"
    if not out2.exists():
        os.link(PART2, out2)
    info = {"name": name, "start": a.start, "stop": a.stop, "passes": a.passes, "alpha": a.alpha,
            "n_layers": len(src) - n_mtp, "schedule": src[:-n_mtp], "bytes": out1.stat().st_size,
            "original_bytes": PART1.stat().st_size, "scale_check_max_rel_err": checked,
            "model": f"/cache/gguf/qwen4/looped/{name}/{out1.name}"}
    (d / "loop.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "schedule"}))


if __name__ == "__main__":
    main()
