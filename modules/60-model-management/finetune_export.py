"""Module 60, section 4 (step 1 of 3): fine-tune with Unsloth, check the result, save a merged model to convert.

    flock /tmp/learn-jax-gpu.lock env IMAGE=localhost/learn-jax-unsloth containers/run.sh \
        python modules/60-model-management/finetune_export.py

Module 20's task (free-text shipping orders to one JSON line) on SmolLM2-360M-Instruct, with Module 57's Unsloth
LoRA settings (rank 8, q_proj + v_proj, 120 steps). Then: greedy answers to 100 test and 100 held-out-template
orders from the fine-tuned model in PyTorch (the reference the exported files must reproduce), and the LoRA merged
into the weights and saved as an ordinary Hugging Face checkpoint (Unsloth's save_pretrained_merged, 16-bit).
Writes runs/60-model-management/ft/: merged/ (the checkpoint), reference.json, train.json.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "runs" / "60-model-management" / "ft"
REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
STEPS, BATCH, LR, WARMUP, RANK, ALPHA = 120, 16, 1e-3, 20, 8, 16
N_EVAL = 100


def load_task():
    spec = importlib.util.spec_from_file_location("m20_task", HERE.parent / "20-lora" / "task.py")
    task = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = task
    spec.loader.exec_module(task)
    return task


def main():
    import numpy as np
    import torch
    from unsloth import FastLanguageModel  # first: it patches transformers on import

    task = load_task()
    splits = task.make_splits()
    model, tokenizer = FastLanguageModel.from_pretrained(REPO, max_seq_length=128, dtype=torch.bfloat16,
                                                         load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(model, r=RANK, lora_alpha=ALPHA, target_modules=["q_proj", "v_proj"],
                                             lora_dropout=0.0, bias="none", use_gradient_checkpointing=False,
                                             random_state=0)
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{snapshot_download(REPO, allow_patterns=['tokenizer.json'])}/tokenizer.json")
    train = task.encode_batch(tok, splits["train"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / WARMUP if s < WARMUP else
                                              0.1 + 0.45 * (1 + math.cos(math.pi * (s - WARMUP) / (STEPS - WARMUP))))
    perm = np.random.default_rng(1).permutation(len(train["tokens"]))
    t0 = time.time()
    model.train()
    losses = []
    for s in range(STEPS):
        idx = perm[(s * BATCH) % (len(perm) - BATCH):][:BATCH]
        x = torch.from_numpy(train["tokens"][idx]).long().cuda()
        m = torch.from_numpy(train["loss_mask"][idx]).cuda()
        logits = model(input_ids=x).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                                reduction="none").view(BATCH, -1)
        loss = (nll * m[:, :-1]).sum() / m.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
    train_s = time.time() - t0

    # the reference answers: greedy generation in PyTorch, Module 20's exact prompt string (no system prompt)
    FastLanguageModel.for_inference(model)
    ref = {}
    for split in ("test", "heldout"):
        rows = []
        for ex in splits[split][:N_EVAL]:
            prompt = task.chatml_prompt(ex["text"])
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            out = model.generate(input_ids=ids, max_new_tokens=48, do_sample=False,
                                 eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"))
            text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            rows.append({"text": ex["text"], "prompt": prompt, "answer": ex["answer"], "pytorch": text})
        ref[split] = rows
        print(split, "exact match in PyTorch:", sum(r["pytorch"] == r["answer"] for r in rows) / len(rows), flush=True)

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(OUT / "merged"), tokenizer, save_method="merged_16bit")
    save_s = time.time() - t0
    (OUT / "reference.json").write_text(json.dumps({"instruction": task.INSTRUCTION, **ref}, indent=1))
    size = sum(f.stat().st_size for f in (OUT / "merged").rglob("*") if f.is_file())
    info = {"repo": REPO, "steps": STEPS, "train_s": train_s, "save_s": save_s, "merged_bytes": size,
            "final_loss": float(np.mean(losses[-10:])), "losses": losses,
            "files": sorted(p.name for p in (OUT / "merged").iterdir())}
    (OUT / "train.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "losses"}), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    main()
