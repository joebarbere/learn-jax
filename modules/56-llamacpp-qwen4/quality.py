"""Module 56's quality measurements on Qwen4-35B-A3B: thinking vs not, and a picture.

    flock /tmp/learn-jax-gpu.lock python3 modules/56-llamacpp-qwen4/quality.py      (on the host, ~30 min)

1. Thinking on vs off, on 16 multi-step arithmetic word problems generated from a fixed seed (exact integer
   answers, so grading is a string match on the final number). Each mode uses Qwen's recommended sampling for it.
   Records accuracy, completion tokens (thinking included), and wall-clock time per problem.
2. Vision: one COCO photo (Module 53's first content image) through the multimodal projector, described in two
   sentences. Records the prompt tokens the image cost and the time.
Starts its own server (Vulkan, 29 layers' experts on the CPU, MTP on: the sweep's best) through sweep.Server.
Writes runs/56-llamacpp-qwen4/quality.json.
"""
from __future__ import annotations

import base64
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sweep as S

N_PROBLEMS = 16


def hard_problems(n=12, seed=57):
    """Harder ones: inclusion–exclusion counts and modular powers, where a model that answers at once often slips."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        if i % 2 == 0:
            N = rng.randint(2000, 9000)
            a, b, c = rng.sample([3, 4, 5, 6, 7, 9, 11, 13], 3)
            ans = sum(1 for x in range(1, N + 1) if (x % a == 0 or x % b == 0) and x % c != 0)
            q = (f"How many integers from 1 to {N} (inclusive) are divisible by {a} or by {b}, but not by {c}?")
        else:
            base, exp, mod = rng.randint(3, 19), rng.randint(200, 900), rng.choice([17, 19, 23, 29, 31, 37, 41, 43])
            ans = pow(base, exp, mod)
            q = f"What is the remainder when {base}^{exp} is divided by {mod}?"
        out.append({"question": q + " Give the final answer as a number on the last line, like: ANSWER: 42",
                    "answer": ans})
    return out


def problems(n=N_PROBLEMS, seed=56):
    """Word problems with three or four steps of integer arithmetic, and their answers."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        boxes, per, sold = rng.randint(12, 48), rng.randint(6, 24), rng.randint(40, 200)
        crates, per_crate = rng.randint(2, 9), rng.randint(15, 60)
        shops = rng.randint(2, 6)
        total = boxes * per - sold + crates * per_crate
        if rng.random() < 0.5:
            q = (f"A warehouse holds {boxes} boxes with {per} lamps in each. It ships out {sold} lamps, then receives "
                 f"{crates} crates of {per_crate} lamps. The lamps are then split as evenly as possible among {shops} "
                 f"shops, and the warehouse keeps the remainder. How many lamps does the warehouse keep?")
            ans = total % shops
        else:
            q = (f"A warehouse holds {boxes} boxes with {per} lamps in each. It ships out {sold} lamps, then receives "
                 f"{crates} crates of {per_crate} lamps. Each of {shops} shops then takes {per_crate // 3} lamps. "
                 f"How many lamps are left in the warehouse?")
            ans = total - shops * (per_crate // 3)
        out.append({"question": q + " Give the final answer as a number on the last line, like: ANSWER: 42",
                    "answer": ans})
    return out


def chat(messages, thinking: bool, max_tokens=6000):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if thinking:       # Qwen's recommended settings per mode (Module 56, section 8)
        body.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0)
    else:
        body.update(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)
    t0 = time.time()
    r = S.post("/v1/chat/completions", body, timeout=3600)
    return r, time.time() - t0


def graded(text: str, answer: int) -> bool:
    m = re.findall(r"ANSWER:\s*(-?[\d,]+)", text or "")
    return bool(m) and int(m[-1].replace(",", "")) == answer


def main():
    S.OUT.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["easy", "hard", "vision"], nargs="*")
    a = ap.parse_args()
    prev = json.loads((S.OUT / "quality.json").read_text()) if (S.OUT / "quality.json").exists() else {}
    srv = S.Server("vulkan", 29, [])
    out = {"server": "vulkan, n_cpu_moe 29, MTP on", "thinking": prev.get("thinking", {}),
           "thinking_hard": prev.get("thinking_hard", {}), "vision": prev.get("vision")}
    sets = [s for s in ("easy", "hard") if not a.only or s in a.only]
    try:
        srv.start()
        for which, thinking in [(w, t) for w in sets for t in (False, True)]:
            rows = []
            for i, p in enumerate(problems() if which == "easy" else hard_problems()):
                r, dt = chat([{"role": "user", "content": p["question"]}], thinking)
                msg = r["choices"][0]["message"]
                rows.append({"i": i, "answer": p["answer"], "correct": graded(msg.get("content"), p["answer"]),
                             "completion_tokens": r["usage"]["completion_tokens"],
                             "reasoning_chars": len(msg.get("reasoning_content") or ""), "seconds": round(dt, 1),
                             "finish": r["choices"][0]["finish_reason"], "content_tail": (msg.get("content") or "")[-160:]})
                print(json.dumps({k: rows[-1][k] for k in ("i", "correct", "completion_tokens", "seconds")}), flush=True)
                srv.watchdog()
            key = "on" if thinking else "off"
            dest = out["thinking"] if which == "easy" else out["thinking_hard"]
            dest[key] = {"accuracy": sum(r["correct"] for r in rows) / len(rows),
                         "mean_tokens": sum(r["completion_tokens"] for r in rows) / len(rows),
                         "mean_seconds": sum(r["seconds"] for r in rows) / len(rows), "rows": rows}
            print(which, key, {k: v for k, v in dest[key].items() if k != "rows"}, flush=True)
        if a.only and "vision" not in a.only:
            return
        # vision: one photo, two sentences
        from glob import glob
        photo = sorted(glob(str(S.CACHE / "learnjax" / "coco" / "val2017" / "*000000000139*")))
        if photo:
            img = base64.b64encode(Path(photo[0]).read_bytes()).decode()
            msgs = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                {"type": "text", "text": "Describe this photo in two sentences."}]}]
            r, dt = chat(msgs, False, max_tokens=200)
            out["vision"] = {"photo": Path(photo[0]).name, "prompt_tokens": r["usage"]["prompt_tokens"],
                             "completion_tokens": r["usage"]["completion_tokens"], "seconds": round(dt, 1),
                             "text": r["choices"][0]["message"]["content"]}
            print(json.dumps(out["vision"]), flush=True)
    finally:
        srv.stop()
        (S.OUT / "quality.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
