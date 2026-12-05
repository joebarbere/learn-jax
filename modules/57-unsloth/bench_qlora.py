"""Module 57: Module 27's QLoRA fine-tune of Qwen3.5-9B, timed with plain PEFT + bitsandbytes and with Unsloth.

    IMAGE=localhost/learn-jax-unsloth containers/run.sh python modules/57-unsloth/bench_qlora.py --impl peft
    IMAGE=localhost/learn-jax-unsloth containers/run.sh python modules/57-unsloth/bench_qlora.py --impl unsloth

Module 27 section 16's setup: Qwen3.5-9B loaded in 4-bit NF4 (double quantization, bf16 compute), frozen; LoRA
rank 16 (α 32) on every linear layer; NL-RX (English → regex) with the loss on the answer only; 16 examples per
step in 4 micro-batches of 4; AdamW 1e-4; gradient checkpointing. Dropout is 0 for both here (Unsloth's fast path
needs it; Module 27 used 0.05). 40 steps each, the same examples in the same order: long enough for a steady
step time and a comparable loss curve, not a full epoch. PyTorch's memory is capped at 12 GiB so a runaway run
fails instead of filling the card that drives the display. Writes runs/57-unsloth/qlora-<impl>.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
OUT = HERE.parents[1] / "runs" / "57-unsloth"
MODEL = "Qwen/Qwen3.5-9B"
STEPS, BS, ACCUM, LR, R = 40, 16, 4, 1e-4, 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["peft", "unsloth"], required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    if a.impl == "unsloth":
        from unsloth import FastLanguageModel
    import torch
    from transformers import AutoTokenizer

    from learnjax.data import nlrx

    torch.cuda.set_per_process_memory_fraction(12 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    data = nlrx("turk")
    tok = AutoTokenizer.from_pretrained(MODEL)

    def prompt(msgs):
        return tok.apply_chat_template([msgs[0], msgs[1]], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    t0 = time.time()
    if a.impl == "unsloth":
        model, _ = FastLanguageModel.from_pretrained(MODEL, max_seq_length=512, dtype=torch.bfloat16, load_in_4bit=True)
    else:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": 0},
                                                     dtype=torch.bfloat16)
    load_s = time.time() - t0
    # every linear layer except the output head, by the leaf names this model uses
    targets = sorted({n.split(".")[-1] for n, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and "lm_head" not in n} |
                     {n.split(".")[-1] for n, m in model.named_modules() if type(m).__name__ == "Linear4bit"})
    if a.impl == "unsloth":
        model = FastLanguageModel.get_peft_model(model, r=R, lora_alpha=2 * R, lora_dropout=0.0, bias="none",
                                                 target_modules=targets, use_gradient_checkpointing="unsloth",
                                                 random_state=0)
    else:
        from peft import LoraConfig, get_peft_model
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                 target_modules=targets))
    ex = []
    for m in data["train"]:
        pr = tok(prompt(m), add_special_tokens=False).input_ids
        ans = tok(m[2]["content"] + tok.eos_token, add_special_tokens=False).input_ids
        ex.append((pr + ans, [-100] * len(pr) + ans))
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rng, order = random.Random(0), []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    times, losses = [], []
    for s in range(a.steps):
        if len(order) < BS:
            order += rng.sample(range(len(ex)), len(ex))
        batch, order = order[:BS], order[BS:]
        mb = BS // ACCUM
        torch.cuda.synchronize()
        ts = time.time()
        total = 0.0
        for k in range(ACCUM):
            idx = batch[k * mb:(k + 1) * mb]
            L = max(len(ex[i][0]) for i in idx)
            ids = torch.tensor([ex[i][0] + [tok.pad_token_id] * (L - len(ex[i][0])) for i in idx], device="cuda")
            lab = torch.tensor([ex[i][1] + [-100] * (L - len(ex[i][1])) for i in idx], device="cuda")
            att = torch.tensor([[1] * len(ex[i][0]) + [0] * (L - len(ex[i][0])) for i in idx], device="cuda")
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            (loss / ACCUM).backward()
            total += loss.item() / ACCUM
        torch.nn.utils.clip_grad_norm_([q for q in params if q.grad is not None], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.time() - ts)
        losses.append(total)
        if s % 10 == 0 or s == a.steps - 1:
            print(f"step {s + 1}/{a.steps} loss {total:.4f} {times[-1]:.2f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
    res = {"impl": a.impl, "model": MODEL, "torch": torch.__version__, "load_s": round(load_s, 1), "targets": targets,
           "trainable": sum(q.numel() for q in params), "steps": a.steps,
           "step_s_median": float(sorted(times[3:])[len(times[3:]) // 2]),
           "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "losses": losses}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"qlora-{a.impl}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "losses"}), flush=True)


if __name__ == "__main__":
    main()
