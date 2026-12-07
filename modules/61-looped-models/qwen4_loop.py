"""Looped Qwen4-35B-A3B on this machine: build each looped copy, measure it against the stock model, delete it.

    flock /tmp/learn-jax-gpu.lock python3 modules/61-looped-models/qwen4_loop.py          (on the host, ~2.5 h)
    python3 modules/61-looped-models/qwen4_loop.py --only stock loop20-24x2              (some variants)

Variants (layers counted from 0, "a" = how much an extra pass writes, see loop_gguf.py):
  stock            the downloaded UD-Q4_K_XL file
  loop20-24x2      layers 20–23 twice (44 layer steps): the block and pass count of Shokou1's GGUF builds
  loop20-24x2-a0.5 the same, the second pass writing half as much (Shokou1's "half-strength", done in the weights)
  loop20-24x3      three times (48 steps)
  loop12-28x2      layers 12–27 twice (56 steps): Titus's block, without his trained adapter

Each variant, with the same placement as Module 56's server (the routed experts of the first 29 stored layers in
system RAM, so `--n-cpu-moe` grows by the number of copied layers and the GPU holds the same experts):
  1. KL divergence from the stock model on held-out WikiText-103 (llama-perplexity, 24 × 512 tokens), the first
     run saving stock's distributions; same-top-token rate and perplexity.
  2. 400 MMLU-Pro questions (stratified by subject, fixed seed), thinking off, one token, the letter with the
     highest log-probability among the options: per-question right/wrong, so variants compare pairwise.
  3. 24 MMLU-Pro questions with thinking on (math, physics, chemistry, engineering; up to 8,000 tokens): stock and
     loop20-24x2 only (~25 min each). With speculative decoding on, so it also records MTP acceptance.
  4. Speed: 3 prompts × 256 generated tokens, thinking off, with MTP on and off.
Writes runs/61-looped-models/qwen4/{name}.json and kld/{name}.txt. Restart the everyday server after
(make qwen4-up): this stops it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "56-llamacpp-qwen4"))
import sweep as S

OUT = REPO / "runs" / "61-looped-models" / "qwen4"
COUT = "/course/runs/61-looped-models/qwen4"
STOCK = "/cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
NCMOE = 29
VARIANTS = {  # name -> (start, stop, passes, alpha); None = stock
    "stock": None,
    "loop20-24x2": (20, 24, 2, 1.0),
    "loop20-24x2-a0.5": (20, 24, 2, 0.5),
    "loop20-24x3": (20, 24, 3, 1.0),
    "loop12-28x2": (12, 28, 2, 1.0),
}
THINK_FOR = ("stock", "loop20-24x2")
# more layers' routed experts in system RAM for the big copy: its 16 copied layers' attention/DeltaNet weights and
# caches stay on the GPU, and with the usual placement the server crossed the 14,000 MiB watchdog limit
EXTRA_CPU = {"loop12-28x2": 2}
LETTERS = "ABCDEFGHIJ"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd))[:200], flush=True)
    return subprocess.run(cmd, check=True, **kw)


def questions():
    """(400 for thinking off, 24 for thinking on) MMLU-Pro questions, saved once (the loader needs pyarrow, which
    the course image has and the host may not)."""
    path = OUT / "mmlu_pro_sample.json"
    if not path.exists():
        sh([str(REPO / "containers/run.sh"), "python", "-c", f"""
import json, random, collections
from learnjax.data import mmlu_pro
rows = mmlu_pro(); rng = random.Random(61)
by = collections.defaultdict(list)
for r in rows: by[r['category']].append(r)
cats = sorted(by); fast = []
for k in range(400): fast.append(by[cats[k % len(cats)]].pop(rng.randrange(len(by[cats[k % len(cats)]]))))
think = []
for k in range(24):
    c = ['math', 'physics', 'chemistry', 'engineering'][k % 4]
    think.append(by[c].pop(rng.randrange(len(by[c]))))
keep = ['question_id', 'question', 'options', 'answer', 'category']
json.dump({{'fast': [{{k: r[k] for k in keep}} for r in fast], 'think': [{{k: r[k] for k in keep}} for r in think]}},
          open('{COUT}/mmlu_pro_sample.json', 'w'))
"""])
    return json.loads(path.read_text())


def prompt(q: dict, thinking: bool) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
    tail = ("Think it through, then give the final answer on the last line as: ANSWER: X" if thinking
            else "Answer with the letter only.")
    return f"The following is a multiple choice question about {q['category']}.\n\n{q['question']}\n\n{opts}\n\n{tail}"


def model_path(name: str) -> str:
    return STOCK if VARIANTS[name] is None else \
        json.loads((S.CACHE / "gguf/qwen4/looped" / name / "loop.json").read_text())["model"]


def build(name: str):
    if VARIANTS[name] is None or (S.CACHE / "gguf/qwen4/looped" / name / "loop.json").exists():
        return
    a, b, n, alpha = VARIANTS[name]
    sh([str(REPO / "containers/llamacpp-dev.sh"), "python3", "modules/61-looped-models/loop_gguf.py",
        "--start", str(a), "--stop", str(b), "--passes", str(n), "--alpha", str(alpha), "--name", name])


def extra_layers(name: str) -> int:
    v = VARIANTS[name]
    return 0 if v is None else (v[2] - 1) * (v[1] - v[0])


def ncmoe_for(name: str) -> int:
    return NCMOE + extra_layers(name) + EXTRA_CPU.get(name, 0)


def kld(name: str) -> dict:
    """llama-perplexity in Module 54's Vulkan build: stock saves its distributions, variants compare to them."""
    (OUT / "kld").mkdir(parents=True, exist_ok=True)
    log = OUT / "kld" / f"{name}.txt"
    wiki = OUT / "wiki.txt"
    if not wiki.exists():
        sh([str(REPO / "containers/run.sh"), "python", "-c", f"""
from learnjax.data import wikitext103
open('{COUT}/wiki.txt', 'w').write('\\n'.join(wikitext103('validation'))[:120_000])"""])
    if not log.exists() or "Final estimate" not in log.read_text():
        base = ["--kl-divergence-base", f"{COUT}/base.kld"]
        if name != "stock":
            if not (OUT / "base.kld").exists():
                raise RuntimeError("run the stock variant first: it saves the distributions the others compare to")
            base += ["--kl-divergence"]
        cmd = ["podman", "run", "--rm", "--name", "learn-jax-loop-kld", "--device", "/dev/dri", "--security-opt",
               "label=disable", "--group-add", "keep-groups", "-v", f"{REPO}:/course", "-v", "learn-jax-cache:/cache",
               "-w", "/course", "localhost/learn-jax-llamacpp-dev", "/cache/llama.cpp/m54/build-vulkan/bin/llama-perplexity",
               "-m", model_path(name), "-f", f"{COUT}/wiki.txt", "-c", "512", "--chunks", "24", "-ngl", "999",
               "--n-cpu-moe", str(ncmoe_for(name)), "-ot", "per_layer_token_embd=CPU", "--fit", "off",
               "--load-mode", "mmap", "--lazy-mode", "on", *base]
        with log.open("w") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            while p.poll() is None:
                if S.vram_mib() > S.VRAM_LIMIT_MIB:
                    subprocess.run(["podman", "rm", "-f", "-t", "0", "learn-jax-loop-kld"], check=False)
                    raise RuntimeError("watchdog: VRAM above the limit during llama-perplexity")
                time.sleep(0.5)
        if p.returncode:
            raise RuntimeError(f"llama-perplexity failed, see {log}")
    t = log.read_text()

    def grab(pat):
        m = re.search(pat, t)
        return float(m.group(1)) if m else None
    return {"ppl": grab(r"Final estimate: PPL = ([\d.]+)") or grab(r"Mean PPL\(Q\)\s*:\s*([\d.]+)"),
            "kld": grab(r"Mean\s+KLD:\s*([\d.]+)"), "same_top": grab(r"Same top p:\s*([\d.]+)")}


def ask(content: str, thinking: bool, max_tokens: int, **extra) -> dict:
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "seed": 1, "chat_template_kwargs": {"enable_thinking": thinking}, **extra}
    if thinking:
        body.update(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)
    return S.post("/v1/chat/completions", body, timeout=3600)


def letter_eval(qs: list[dict]) -> dict:
    rows, pp = [], []
    for q in qs:
        r = ask(prompt(q, False), False, 1, temperature=0.0, logprobs=True, top_logprobs=20)
        top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        allowed = LETTERS[:len(q["options"])]
        cand = [(t["logprob"], t["token"].strip()) for t in top if t["token"].strip() in allowed]
        pick = max(cand)[1] if cand else "?"
        rows.append({"id": q["question_id"], "pick": pick, "correct": pick == q["answer"]})
        pp.append(r["timings"]["prompt_per_second"])
    return {"accuracy": sum(r["correct"] for r in rows) / len(rows), "rows": rows,
            "prompt_tok_s": sorted(pp)[len(pp) // 2]}


def think_eval(qs: list[dict]) -> dict:
    rows = []
    for q in qs:
        t0 = time.time()
        r = ask(prompt(q, True), True, 8000)
        msg = r["choices"][0]["message"]
        m = re.findall(r"ANSWER:\s*\**\(?([A-J])\b", msg.get("content") or "")
        tm = r.get("timings", {})
        rows.append({"id": q["question_id"], "pick": m[-1] if m else "?", "correct": bool(m) and m[-1] == q["answer"],
                     "tokens": r["usage"]["completion_tokens"], "seconds": round(time.time() - t0, 1),
                     "finish": r["choices"][0]["finish_reason"], "tok_s": tm.get("predicted_per_second"),
                     "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted")})
        print(json.dumps(rows[-1]), flush=True)
    return {"accuracy": sum(r["correct"] for r in rows) / len(rows), "rows": rows}


SPEED_PROMPTS = ["Write a short paragraph explaining how a refrigerator moves heat out of its interior.",
                 "List ten everyday uses of vinegar, one sentence each.",
                 "Describe, in plain words, how a bill becomes a law in a parliamentary democracy."]


def speed() -> dict:
    tg, dn, da = [], 0, 0
    for p in SPEED_PROMPTS:
        r = ask(p, False, 256, temperature=0.0, ignore_eos=True)
        tm = r["timings"]
        tg.append(tm["predicted_per_second"])
        dn, da = dn + (tm.get("draft_n") or 0), da + (tm.get("draft_n_accepted") or 0)
    return {"tok_s": sum(tg) / len(tg), "draft_n": dn, "draft_accepted": da}


def run(name: str, qs: dict):
    path = OUT / f"{name}.json"
    res = json.loads(path.read_text()) if path.exists() else {"name": name, "variant": VARIANTS[name]}
    build(name)
    if "kld" not in res:
        res["kld"] = kld(name)
        path.write_text(json.dumps(res))
        print(name, res["kld"], flush=True)
    os.environ["MODEL"] = model_path(name)
    ncmoe = ncmoe_for(name)
    res["ncmoe"] = ncmoe
    need = [k for k in ("letters", "speed_mtp", "think") if k not in res and (k != "think" or name in THINK_FOR)]
    if need:
        srv = S.Server("vulkan", ncmoe, [])
        res["load_s"] = round(srv.start(), 1)
        res["vram_mib"] = round(S.vram_mib())
        try:
            if "letters" in need:
                res["letters"] = letter_eval(qs["fast"])
                path.write_text(json.dumps(res))
                print(name, "letters", res["letters"]["accuracy"], flush=True)
            if "speed_mtp" in need:
                res["speed_mtp"] = speed()
                path.write_text(json.dumps(res))
                print(name, "speed MTP", res["speed_mtp"], flush=True)
            if "think" in need:
                res["think"] = think_eval(qs["think"])
                path.write_text(json.dumps(res))
                print(name, "think", res["think"]["accuracy"], flush=True)
        finally:
            srv.stop()
    if "speed" not in res:
        srv = S.Server("vulkan", ncmoe, ["MTP=0"])
        srv.start()
        try:
            res["speed"] = speed()
        finally:
            srv.stop()
        path.write_text(json.dumps(res))
        print(name, "speed", res["speed"], flush=True)
    os.environ.pop("MODEL", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(VARIANTS))
    ap.add_argument("--keep", action="store_true", help="keep the looped GGUF files (2.3–9 GB extra each)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    off = Path("/sys/class/drm/card1/device/pp_od_clk_voltage").read_text().split()[-1]
    if off != "-100mV":
        raise SystemExit(f"GPU undervolt offset is {off}, not -100mV: reapply it first")
    subprocess.run([str(REPO / "modules/56-llamacpp-qwen4/serve.sh"), "stop"], check=False)
    qs = questions()
    for name in a.only or list(VARIANTS):
        run(name, qs)
        if not a.keep and VARIANTS[name] is not None:
            sh([str(REPO / "containers/llamacpp-dev.sh"), "python3", "modules/61-looped-models/loop_gguf.py",
                "--remove", name])
    (OUT / "base.kld").unlink(missing_ok=True) if not a.only else None


if __name__ == "__main__":
    main()
