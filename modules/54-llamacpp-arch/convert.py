"""Write module 54's trained speedgpt as a GGUF file (the converter half of adding an architecture).

    containers/llamacpp-dev.sh python3 modules/54-llamacpp-arch/convert.py [run_dir] [--outtype f32|f16]

Runs in the llama.cpp dev container with the *patched* gguf-py (/cache/llama.cpp/m54/gguf-py), which knows
MODEL_ARCH.SPEEDGPT. It reads params.npz and config.json (written by train.py) and the detective tokenizer, and
writes <run_dir>/gguf/speedgpt-<outtype>.gguf. A real upstream port would subclass TextModel in
convert_hf_to_gguf.py instead; for weights that aren't in Hugging Face format, writing the file directly with
GGUFWriter is simpler and shows every step. The weight layout comes from the exercises' `to_gguf` (or the
reference solution with LEARNJAX_SOLUTIONS=1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/cache/llama.cpp/m54/gguf-py")
import gguf

TOKENIZER = Path("/cache/learnjax/detective/tokenizer.json")


def load_params(run: Path) -> tuple[dict, dict]:
    """The flat npz keyed like "['layers']['wq']" -> a nested dict, without JAX (this container has none)."""
    z = np.load(run / "params.npz")
    params: dict = {}
    for k in z.files:
        parts = [p.strip("'") for p in k.strip("[]").split("][")]
        d = params
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = z[k]
    return params, json.loads((run / "config.json").read_text())["model"]


def impl():
    """The learner's exercises (to_gguf), or the reference solutions."""
    import importlib.util
    name = "solutions" if os.environ.get("LEARNJAX_SOLUTIONS") == "1" else "exercises"
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_tokenizer(w: gguf.GGUFWriter) -> None:
    tok = json.loads(TOKENIZER.read_text())
    vocab = tok["model"]["vocab"]
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    special = {a["id"] for a in tok["added_tokens"] if a.get("special")}
    merges = [m if isinstance(m, str) else " ".join(m) for m in tok["model"]["merges"]]
    w.add_tokenizer_model("gpt2")                 # byte-level BPE
    w.add_tokenizer_pre("gpt-2")                  # GPT-2's pre-tokenizer regex (Module 27 checked it matches)
    w.add_token_list(tokens)
    w.add_token_types([gguf.TokenType.CONTROL if i in special else gguf.TokenType.NORMAL for i in range(len(tokens))])
    w.add_token_merges(merges)
    w.add_bos_token_id(0)                         # <|doc|> separates documents: it starts every text
    w.add_eos_token_id(0)
    w.add_add_bos_token(True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", type=Path, default=Path("/course/runs/54-llamacpp-arch"))
    ap.add_argument("--outtype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--bug", action="store_true",
                    help="plant a bug for the lesson's debugging section: layer 2's attn_q written untransposed")
    a = ap.parse_args(argv)

    params, cfg = load_params(a.run)
    tensors = impl().to_gguf(params, cfg)
    if a.bug:   # (d, d) is square, so the file still loads; only the numbers are wrong
        tensors["blk.2.attn_q.weight"] = np.ascontiguousarray(tensors["blk.2.attn_q.weight"].T)
    out = a.run / "gguf" / f"speedgpt-{a.outtype}{'-bug' if a.bug else ''}.gguf"
    out.parent.mkdir(parents=True, exist_ok=True)

    w = gguf.GGUFWriter(str(out), "speedgpt")
    d, H, L = cfg["d_model"], cfg["n_heads"], cfg["n_layers"]
    w.add_name("speedgpt-detective (learn-jax module 54)")
    w.add_context_length(cfg["seq_len"])
    w.add_embedding_length(d)
    w.add_block_count(L)
    w.add_feed_forward_length(cfg["d_ff"])
    w.add_head_count(H)
    w.add_head_count_kv(H)
    w.add_rope_dimension_count(d // H)
    w.add_rope_freq_base(cfg["rope_theta"])
    w.add_layer_norm_rms_eps(cfg["eps"])
    w.add_final_logit_softcapping(cfg["softcap"])
    w.add_value_embd_scale([float(s) for s in params["ve_scale"]])
    w.add_file_type(gguf.LlamaFileType.ALL_F32 if a.outtype == "f32" else gguf.LlamaFileType.MOSTLY_F16)
    add_tokenizer(w)

    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, np.float32)
        if a.outtype == "f16" and arr.ndim == 2:        # matrices in f16, norms and scales stay f32
            arr = arr.astype(np.float16)
        w.add_tensor(name, arr)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)")


if __name__ == "__main__":
    main()
