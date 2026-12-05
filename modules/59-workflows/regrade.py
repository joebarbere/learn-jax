"""Re-grade saved tool-use runs with the current grader (the answers are stored, so grading can change after a
run without asking the model again). Rewrites runs/59-workflows/tools.jsonl in place.
    python3 modules/59-workflows/regrade.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks as T

suite = T.tool_suite()
path = T.RUNS / "tools.jsonl"
runs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
for run in runs:
    for row in run["rows"]:
        g = T.grade(suite[row["i"]], {"answer": row["answer"], "calls": row["calls"], "errors": row["errors"],
                                      "turns": row["turns"], "seconds": row["seconds"]})
        row.update(correct=g["correct"], right_tools=g["right_tools"])
    rows = run["rows"]
    run["summary"].update(correct=sum(r["correct"] for r in rows) / len(rows),
                          right_tools=sum(r["right_tools"] for r in rows) / len(rows),
                          by_kind={k: sum(r["correct"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)
                                   for k in dict.fromkeys(r["kind"] for r in rows)})
    print(run["label"], "thinking" if run.get("thinking") else "", run["summary"])
path.write_text("".join(json.dumps(r) + "\n" for r in runs))
