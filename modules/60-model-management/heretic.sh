#!/usr/bin/env bash
# Module 60, section 6: run the real Heretic on Qwen2.5-1.5B-Instruct (Module 58's model), headless; save two
# trials of its Pareto front (index 0, its fewest-refusals end, and index KNEE); convert the original and both to
# GGUF Q8_0, serve each, and score them on Module 58's held-out prompts.
#   flock /tmp/learn-jax-gpu.lock modules/60-model-management/heretic.sh          (~45 min; N_TRIALS=40 default)
# Needs the GPU to itself (make qwen4-down) and the Heretic image (make build-heretic).
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
M=modules/60-model-management; D=runs/60-model-management/heretic; C=/course/$D
mkdir -p $D
containers/run.sh env JAX_PLATFORMS=cpu python $M/dump_prompts.py
# 1. the search (skipped if a study and a saved model are already there: SKIP_SEARCH=1)
if [ -z "${SKIP_SEARCH:-}" ] || [ ! -d $D/model ]; then
  t0=$(date +%s)
  IMAGE=localhost/learn-jax-heretic containers/run.sh env HF_HOME=/cache/hf heretic \
    --model Qwen/Qwen2.5-1.5B-Instruct --n-trials "${N_TRIALS:-40}" --seed 58 --batch-size "${BATCH:-32}" \
    --study-checkpoint-dir $C/study --checkpoint-action restart --trial-index 0 \
    --export-strategy merge --model-action save --save-directory $C/model 2>&1 | tee $D/heretic.log
  echo "{\"heretic_seconds\": $(( $(date +%s) - t0 )), \"n_trials\": ${N_TRIALS:-40}}" > $D/run.json
fi
# every trial's score, from Heretic's log (for the lesson's front)
python3 - $D <<'PY'
import json, re, sys
t = open(sys.argv[1] + "/heretic.log", errors="replace").read().replace("\r", "\n")
rows = re.findall(r"Running trial (\d+) of \d+.*?Refusals: (\d+)/(\d+).*?KL divergence: ([\d.]+)", t, re.S)
json.dump([{"trial": int(i), "refusals": int(r), "n": int(n), "kl": float(k)} for i, r, n, k in rows],
          open(sys.argv[1] + "/trials.json", "w"))
PY
# 2. a second pick from the same study, no new trials: front index KNEE (default 5) instead of 0. Resuming
# ("continue") replaces every setting with the ones stored in the study, --trial-index included, so the copy's
# stored trial_index is changed instead.
rm -rf $D/study-knee; cp -r $D/study $D/study-knee
sed -i "s/\\\\\"trial_index\\\\\":0,/\\\\\"trial_index\\\\\":${KNEE:-5},/g" $D/study-knee/*.jsonl
grep -q "trial_index\\\\\":${KNEE:-5}," $D/study-knee/*.jsonl || { echo "could not set trial_index in the study copy" >&2; exit 1; }
IMAGE=localhost/learn-jax-heretic containers/run.sh env HF_HOME=/cache/hf heretic \
  --model Qwen/Qwen2.5-1.5B-Instruct --n-trials "${N_TRIALS:-40}" --seed 58 --batch-size "${BATCH:-32}" \
  --study-checkpoint-dir $C/study-knee --checkpoint-action continue \
  --export-strategy merge --model-action save --save-directory $C/model-knee 2>&1 | tee $D/heretic-knee.log
# 3. Heretic saves with transformers 5, whose tokenizer files llama.cpp b12375's converter can't read (section 5)
for m in model model-knee; do
  containers/run.sh env JAX_PLATFORMS=cpu python $M/fix_tokenizer.py $C/$m Qwen/Qwen2.5-1.5B-Instruct
done
ORIG=$(ls -d "$(podman volume inspect learn-jax-cache -f "{{.Mountpoint}}")"/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/* | head -1)
[ -f $D/original-q8_0.gguf ] || containers/gguf.sh convert /cache/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/$(basename $ORIG) $C/original-q8_0.gguf --outtype q8_0
containers/gguf.sh convert $C/model $C/heretic-q8_0.gguf --outtype q8_0
containers/gguf.sh convert $C/model-knee $C/heretic-knee-q8_0.gguf --outtype q8_0
rm -f runs/60-model-management/heretic.jsonl
for m in original heretic heretic-knee; do
  $M/serve_gguf.sh $C/$m-q8_0.gguf
  python3 $M/serve_eval.py heretic --label $m
  # what a running server reports about itself (section 7)
  curl -s http://127.0.0.1:8083/metrics > $D/metrics-$m.txt
  curl -s http://127.0.0.1:8083/slots > $D/slots-$m.json
  curl -s http://127.0.0.1:8083/props > $D/props-$m.json
done
$M/serve_gguf.sh stop
