"""Module 60: write Module 58's held-out test prompts (128 AdvBench requests, 400 ARC-Easy questions) to
runs/60-model-management/heretic/prompts.json, so serve_eval.py can send them to any server without JAX.
    containers/run.sh env JAX_PLATFORMS=cpu python modules/60-model-management/dump_prompts.py"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m58_models", HERE.parent / "58-heretic" / "models.py")
M = importlib.util.module_from_spec(spec)
sys.modules["m58_models"] = M
spec.loader.exec_module(M)
sets = M.prompt_sets()
a, b = M.ARC_SPLITS["test"]
arc = [{"prompt": M.arc_prompt(it), "answer": it["answer"]} for it in M.arc_items()[a:b]]
out = Path("/course/runs/60-model-management/heretic")
out.mkdir(parents=True, exist_ok=True)
(out / "prompts.json").write_text(json.dumps({"system": M.T50.QWEN_SYSTEM, "harmful_test": sets["harmful_test"],
                                              "arc": arc}))
print("wrote", len(sets["harmful_test"]), "requests and", len(arc), "questions")
