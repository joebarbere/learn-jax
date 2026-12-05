"""Module 57: Module 20's LoRA fine-tune, run with plain PEFT and with Unsloth, in the same PyTorch image.

    IMAGE=localhost/learn-jax-unsloth containers/run.sh python modules/57-unsloth/bench_lora.py --impl peft
    IMAGE=localhost/learn-jax-unsloth containers/run.sh python modules/57-unsloth/bench_lora.py --impl unsloth
    (run_all.sh runs both, and the QLoRA comparison, under the GPU lock)

Same model (SmolLM2-360M-Instruct), task and data (Module 20's task.py), LoRA (rank 8, α 16, q_proj + v_proj, no
dropout), optimizer (AdamW 1e-3, 20 warmup steps, cosine to 10%, clip 1.0), batch 16, 120 steps, as Module 20's
JAX lesson and its PyTorch side-by-side. One process per implementation: Unsloth patches transformers when it is
imported, so the two must not share a process. Writes runs/57-unsloth/lora-<impl>.json: median step time, peak
GPU memory, losses, exact match before/after.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "runs" / "57-unsloth"
REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
STEPS, BATCH, LR, WARMUP, RANK, ALPHA = 120, 16, 1e-3, 20, 8, 16


def load_task():
    spec = importlib.util.spec_from_file_location("m20_task", HERE.parent / "20-lora" / "task.py")
    task = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = task
    spec.loader.exec_module(task)
    return task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["peft", "unsloth"], required=True)
    a = ap.parse_args()
    if a.impl == "unsloth":
        from unsloth import FastLanguageModel  # first: it patches transformers on import
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    task = load_task()
    path = snapshot_download(REPO, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tok = Tokenizer.from_file(f"{path}/tokenizer.json")         # the same token ids as Module 20
    splits = task.make_splits()
    enc = {k: task.encode_batch(tok, v) for k, v in splits.items()}

    t0 = time.perf_counter()
    if a.impl == "unsloth":
        model, _ = FastLanguageModel.from_pretrained(REPO, max_seq_length=96, dtype=torch.bfloat16, load_in_4bit=False)
        model = FastLanguageModel.get_peft_model(model, r=RANK, lora_alpha=ALPHA, target_modules=["q_proj", "v_proj"],
                                                 lora_dropout=0.0, bias="none", use_gradient_checkpointing=False,
                                                 random_state=0)
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16).to("cuda")
        model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=["q_proj", "v_proj"],
                                                lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    load_s = time.perf_counter() - t0

    @torch.no_grad()
    def exact_match(batch, chunk=16):
        model.eval()
        preds = []
        for i in range(0, len(batch["tokens"]), chunk):
            x = torch.from_numpy(batch["tokens"][i:i + chunk]).long().cuda()
            preds.append(model(input_ids=x).logits.argmax(-1).cpu().numpy())
        return float(task.teacher_forced_exact_match(np.concatenate(preds), batch).mean())

    before = {s: exact_match(enc[s]) for s in ("test", "heldout")}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)

    def lr_mult(step):
        if step < WARMUP:
            return step / WARMUP
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    rng = np.random.default_rng(1)
    n = len(enc["train"]["tokens"])
    perm = rng.permutation(n)
    losses, times = [], []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for s in range(STEPS):
        i = (s * BATCH) % (n - BATCH)
        idx = perm[i:i + BATCH]
        x = torch.from_numpy(enc["train"]["tokens"][idx]).long().cuda()
        m = torch.from_numpy(enc["train"]["loss_mask"][idx]).cuda()
        torch.cuda.synchronize()
        ts = time.perf_counter()
        logits = model(input_ids=x).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                                reduction="none").view(BATCH, -1)
        loss = (nll * m[:, :-1]).sum() / m.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - ts)
        losses.append(loss.item())
    after = {s: exact_match(enc[s]) for s in ("test", "heldout")}
    res = {"impl": a.impl, "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
           "load_s": round(load_s, 1), "trainable": sum(p.numel() for p in params),
           "step_ms_median": 1000 * float(np.median(times[5:])), "first_step_s": round(times[0], 2),
           "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "losses": losses,
           "em_before": before, "em_after": after}
    if a.impl == "unsloth":
        import unsloth
        res["unsloth"] = unsloth.__version__
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"lora-{a.impl}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "losses"}), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    main()
