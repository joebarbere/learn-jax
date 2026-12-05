"""Module 59's measurements, run on the host (standard library only) against local servers.

    python3 modules/59-workflows/run_all.py tools  --label qwen4      [--thinking]     # Qwen4 on :8080
    python3 modules/59-workflows/run_all.py tools  --label coder-1.5b --base http://127.0.0.1:8081 --model x
    python3 modules/59-workflows/run_all.py orders --label qwen4
    python3 modules/59-workflows/run_all.py batch  --label qwen4
    python3 modules/59-workflows/run_all.py vision --label qwen4                      # needs make-receipts first
    python3 modules/59-workflows/run_all.py embed                                     # the embedding server, :8082

Each part appends one JSON line per run to runs/59-workflows/<part>.jsonl (label, settings, per-task rows and
a summary), so runs with different models and settings sit side by side. run_all.sh starts the servers and
runs everything.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks as T

RUNS = T.RUNS


def _append(part, row):
    RUNS.mkdir(parents=True, exist_ok=True)
    with (RUNS / f"{part}.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def part_tools(a):
    T.make_sandbox()
    rows = []
    for i, task in enumerate(T.tool_suite()):
        try:
            run = T.agent(a.base, a.model, task["q"], thinking=a.thinking)
        except Exception as e:  # noqa: BLE001  (one failed task must not end the run)
            run = {"answer": None, "calls": [], "turns": 0, "errors": 1, "seconds": 0.0, "exception": str(e)[:300]}
        g = T.grade(task, run)
        rows.append({"i": i, "kind": task["kind"], "q": task["q"], "answer": (run.get("answer") or "")[:400],
                     "calls": run["calls"], **g, **({"exception": run["exception"]} if "exception" in run else {})})
        print(json.dumps({k: rows[-1][k] for k in ("i", "kind", "correct", "right_tools", "n_calls", "seconds")}),
              flush=True)
    summ = {"correct": sum(r["correct"] for r in rows) / len(rows),
            "right_tools": sum(r["right_tools"] for r in rows) / len(rows),
            "mean_seconds": sum(r["seconds"] for r in rows) / len(rows),
            "by_kind": {k: sum(r["correct"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)
                        for k in dict.fromkeys(r["kind"] for r in rows)}}
    print(a.label, summ, flush=True)
    _append("tools", {"label": a.label, "thinking": a.thinking, "summary": summ, "rows": rows})


def part_orders(a):
    rows = []
    suite = T.order_suite()
    for schema in (False, True):
        for i, o in enumerate(suite):
            raw, dt = T.extract(a.base, a.model, o["text"], schema=schema, thinking=a.thinking)
            rows.append({"i": i, "schema": schema, "raw": raw[:500], "seconds": round(dt, 2),
                         **T.grade_order(raw, o["truth"])})
    summ = {}
    for schema in (False, True):
        rs = [r for r in rows if r["schema"] == schema]
        summ["schema" if schema else "prompt only"] = {
            "parsed": sum(r["parsed"] for r in rs) / len(rs), "fenced": sum(r["fenced"] for r in rs) / len(rs),
            "fields": sum(r["fields"] for r in rs) / (6 * len(rs)),
            "all_six": sum(r["fields"] == 6 for r in rs) / len(rs), "mean_seconds": sum(r["seconds"] for r in rs) / len(rs)}
    print(a.label, summ, flush=True)
    _append("orders", {"label": a.label, "thinking": a.thinking, "summary": summ, "rows": rows})


def part_batch(a):
    jobs = T.summary_jobs(16)
    T.chat(a.base, a.model, [{"role": "user", "content": "Say ok."}], max_tokens=4)          # warm up
    out = []
    for c in (1, 2, 4, 8):
        r = T.batch(a.base, a.model, jobs, c)
        r["tok_s"] = r["completion_tokens"] / r["wall_s"]
        out.append(r)
        print(a.label, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "latency_s"},
              flush=True)
    _append("batch", {"label": a.label, "runs": out})


def part_vision(a):
    truth = json.loads((RUNS / "receipts" / "truth.json").read_text())
    schema = {"type": "object", "additionalProperties": False, "required": ["store", "date", "total", "n_items"],
              "properties": {"store": {"type": "string"}, "date": {"type": "string"}, "total": {"type": "number"},
                             "n_items": {"type": "integer"}}}
    rows = []
    for name, t in truth.items():
        img = base64.b64encode((RUNS / "receipts" / name).read_bytes()).decode()
        msgs = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}},
            {"type": "text", "text": "Read this receipt. Return JSON: store (name), date (YYYY-MM-DD), total (number), "
                                     "n_items (how many line items)."}]}]
        t0 = time.time()
        r = T.chat(a.base, a.model, msgs, response_format={"type": "json_schema", "json_schema": {
            "name": "receipt", "schema": schema, "strict": True}}, max_tokens=300)
        dt = time.time() - t0
        raw = r["choices"][0]["message"].get("content") or ""
        try:
            got = json.loads(raw)
        except Exception:  # noqa: BLE001  (unparseable reply = all fields wrong)
            got = {}
        ok = {"store": str(got.get("store", "")).strip().lower() == t["store"].lower(),
              "date": got.get("date") == t["date"],
              "total": isinstance(got.get("total"), (int, float)) and abs(got["total"] - t["total"]) < 0.005,
              "n_items": got.get("n_items") == t["n_items"]}
        rows.append({"image": name, "raw": raw[:300], "ok": ok, "prompt_tokens": r["usage"]["prompt_tokens"],
                     "seconds": round(dt, 2)})
        print(name, ok, flush=True)
    summ = {k: sum(r["ok"][k] for r in rows) / len(rows) for k in ("store", "date", "total", "n_items")}
    summ["all_four"] = sum(all(r["ok"].values()) for r in rows) / len(rows)
    summ["mean_seconds"] = sum(r["seconds"] for r in rows) / len(rows)
    summ["mean_prompt_tokens"] = sum(r["prompt_tokens"] for r in rows) / len(rows)
    print(a.label, summ, flush=True)
    _append("vision", {"label": a.label, "summary": summ, "rows": rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["tools", "orders", "batch", "vision"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()
    {"tools": part_tools, "orders": part_orders, "batch": part_batch, "vision": part_vision}[a.part](a)


if __name__ == "__main__":
    main()
