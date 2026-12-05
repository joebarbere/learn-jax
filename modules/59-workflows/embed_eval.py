"""Module 59, section 7: search the course's own lessons from the shell with `llm` and a local embedding model.

    python3 modules/59-workflows/embed_eval.py        # needs the embedding server on :8082 and llm-local-embed

Writes each lesson's title and goal to runs/59-workflows/docs/<slug>.md, indexes them with
`llm embed-multi`, asks 12 questions whose answer is one known module, and records where that module ranks, with
and without Qwen3-Embedding's query instruction. Results: runs/59-workflows/embed.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "59-workflows"
DOCS = RUNS / "docs"
DB = RUNS / "embeddings.db"
INSTRUCT = "Instruct: Given a question, retrieve the course lesson that answers it\nQuery: "
QUESTIONS = [
    ("How do I serve a model that is bigger than my GPU's memory?", "56-llamacpp-qwen4"),
    ("Why does my model refuse some requests, and can that be removed from the weights?", "50-uncensored-models"),
    ("How do I make a small model call tools reliably?", "39-agents"),
    ("What is LoRA and how do I fine-tune with it?", "20-lora"),
    ("How do I quantize a model to GGUF and run it in LM Studio?", "27-lmstudio"),
    ("How does retrieval with BM25 and rerankers work?", "38-rag"),
    ("What is speculative decoding?", "18-inference"),
    ("How do I measure whether my model got better, with benchmarks?", "21-evaluation"),
    ("How does a mixture of experts route tokens?", "17-modern-llm"),
    ("Can I edit a network's weights by hand to make it compute something?", "46-weights-by-hand"),
    ("How do I find features inside a model's activations?", "47-reading-activations"),
    ("What is JIT compilation in JAX and why is it fast?", "06-jit-xla"),
]


def write_docs():
    DOCS.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted((ROOT / "modules").glob("*/lesson.py")):
        s = p.read_text()
        title = re.search(r"^\s*# (\d+\w? · .+)$", s, re.MULTILINE)
        goal = re.search(r"\*\*Goal:\*\*(.+?)\n\s*\n", s, re.DOTALL)
        if title and goal:
            text = title.group(1) + "\n\n" + re.sub(r"\s+", " ", goal.group(1)).strip()
            (DOCS / f"{p.parent.name}.md").write_text(text)
            n += 1
    return n


def llm(*args):
    return subprocess.run(["llm", *args], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL).stdout


def main():
    n = write_docs()
    DB.unlink(missing_ok=True)
    llm("embed-multi", "lessons", "-m", "local-embed", "--files", str(DOCS), "*.md", "-d", str(DB), "--store")
    out = {"n_docs": n, "questions": []}
    for q, want in QUESTIONS:
        row = {"q": q, "want": want}
        for name, text in (("plain", q), ("instruct", INSTRUCT + q)):
            hits = [json.loads(x)["id"].removesuffix(".md")
                    for x in llm("similar", "lessons", "-c", text, "-n", str(n), "-d", str(DB)).splitlines()]
            row[name] = hits.index(want) + 1 if want in hits else None
            row[name + "_top3"] = hits[:3]
        out["questions"].append(row)
        print(json.dumps({k: row[k] for k in ("want", "plain", "instruct")}), flush=True)
    for name in ("plain", "instruct"):
        ranks = [r[name] for r in out["questions"]]
        out[name] = {"hit1": sum(r == 1 for r in ranks) / len(ranks), "hit3": sum(r is not None and r <= 3 for r in ranks)
                     / len(ranks), "mrr": sum(1 / r for r in ranks if r) / len(ranks)}
    print({k: out[k] for k in ("n_docs", "plain", "instruct")})
    (RUNS / "embed.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
