#!/usr/bin/env bash
# Module 60, section 4: fine-tune → merged checkpoint → GGUF (f16, Q8_0, Q4_K_M) → served → checked (~10 min).
#   flock /tmp/learn-jax-gpu.lock modules/60-model-management/pipeline.sh
# Needs the GPU to itself (stop Qwen4 first: make qwen4-down). Times every step into runs/60-model-management/pipeline.json.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
M=modules/60-model-management; D=runs/60-model-management/ft; C=/course/$D
declare -A T
step() { local name=$1; shift; local t0=$(date +%s.%N); "$@"; T[$name]=$(echo "$(date +%s.%N) - $t0" | bc); }
if [ -z "${SKIP_FINETUNE:-}" ] || [ ! -f $D/merged/model.safetensors ]; then
  step finetune env IMAGE=localhost/learn-jax-unsloth containers/run.sh python $M/finetune_export.py
fi
step fix_tokenizer containers/run.sh env JAX_PLATFORMS=cpu python $M/fix_tokenizer.py $C/merged HuggingFaceTB/SmolLM2-360M-Instruct
step convert_f16 containers/gguf.sh convert $C/merged $C/smollm2-orders-f16.gguf --outtype f16
step quantize_q8_0 containers/gguf.sh quantize $C/smollm2-orders-f16.gguf $C/smollm2-orders-q8_0.gguf Q8_0
step quantize_q4_k_m containers/gguf.sh quantize $C/smollm2-orders-f16.gguf $C/smollm2-orders-q4_k_m.gguf Q4_K_M
rm -f runs/60-model-management/ft.jsonl
for q in f16 q8_0 q4_k_m; do
  step "serve_$q" $M/serve_gguf.sh $C/smollm2-orders-$q.gguf
  step "eval_$q" python3 $M/serve_eval.py ft --label $q
done
$M/serve_gguf.sh stop
python3 - "$D" <<PY
import json, os, sys
d = sys.argv[1]
times = {$(for k in "${!T[@]}"; do printf '"%s": %s, ' "$k" "${T[$k]}"; done)}
old = json.load(open(os.path.join(os.path.dirname(d), 'pipeline.json'))) if os.path.exists(os.path.join(os.path.dirname(d), 'pipeline.json')) else {}
times = {**old.get('seconds', {}), **times}
sizes = {f: os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if f.endswith(".gguf")}
json.dump({"seconds": times, "gguf_bytes": sizes}, open(os.path.join(os.path.dirname(d), "pipeline.json"), "w"), indent=1)
print(times, sizes)
PY
