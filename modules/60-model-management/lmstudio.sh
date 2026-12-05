#!/usr/bin/env bash
# Module 60, section 3: the fine-tuned GGUF from pipeline.sh, imported into LM Studio and served headless with
# its `lms` CLI, then checked like the llama-server copies (~3 min). Needs LM Studio installed on the host (its
# daemon runs without the app window) and the GPU free of other servers.
#   flock /tmp/learn-jax-gpu.lock modules/60-model-management/lmstudio.sh
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
L="${LMS:-$HOME/.lmstudio/bin/lms}"
M=modules/60-model-management; O=runs/60-model-management; F=$O/ft/smollm2-orders-q8_0.gguf
{ echo "## lms import"; $L import -y -c --user-repo learnjax/smollm2-orders "$F" </dev/null 2>&1 | tail -3; } | tee $O/lmstudio.log
key=$($L ls --json </dev/null | python3 -c "import json,sys; print(next(m['modelKey'] for m in json.load(sys.stdin) if 'smollm2-orders' in json.dumps(m)))")
echo "model key: $key" | tee -a $O/lmstudio.log
{ echo "## lms load --estimate-only"; $L load "$key" --estimate-only --gpu max -c 4096 </dev/null 2>&1 | tail -8; } | tee -a $O/lmstudio.log
before=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
t0=$(date +%s.%N)
$L load "$key" --gpu max -c 4096 --identifier smollm2-orders -y </dev/null 2>&1 | tail -2 | tee -a $O/lmstudio.log
load_s=$(echo "$(date +%s.%N) - $t0" | bc)
after=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
$L server start --port 1234 </dev/null 2>&1 | tail -1 | tee -a $O/lmstudio.log
$L ps </dev/null 2>&1 | tee -a $O/lmstudio.log
python3 $M/serve_eval.py ft --label lmstudio-q8_0 --base http://127.0.0.1:1234 --model smollm2-orders
echo "{\"load_s\": $load_s, \"vram_before_mib\": $before, \"vram_after_mib\": $after}" > $O/lmstudio.json
$L unload --all </dev/null >/dev/null 2>&1 || true
$L server stop </dev/null >/dev/null 2>&1 || true
cat $O/lmstudio.json
