#!/usr/bin/env bash
# Module 54's long run, end to end (~20 min the first time, mostly the two llama.cpp builds; ~3 min after that):
#   modules/54-llamacpp-arch/run_port.sh
# 1. train speedgpt in JAX (skipped if runs/54-llamacpp-arch/params.npz exists)
# 2. build llama.cpp b12973 + speedgpt.patch, CPU and Vulkan (build.sh, in the llama.cpp dev container)
# 3. convert to GGUF (f32, f16, and a planted-bug f32), quantize to Q8_0 and Q4_0
# 4. show the stock llama.cpp image refusing the file
# 5. run every variant through dump-logits (CPU and Vulkan, prefill and step, default and precise), benchmark,
#    generate a sample
# 6. compare everything with the JAX reference (compare.py -> runs/54-llamacpp-arch/results.json)
# GPU steps take /tmp/learn-jax-gpu.lock. Uses your exercises' to_gguf / compare functions, or the reference
# solutions with LEARNJAX_SOLUTIONS=1.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
M=modules/54-llamacpp-arch; R=runs/54-llamacpp-arch; CR=/course/$R
DEV=containers/llamacpp-dev.sh
LOCK=(flock /tmp/learn-jax-gpu.lock)
BIN=/cache/llama.cpp/m54/build
STOCK=ghcr.io/ggml-org/llama.cpp:server-vulkan-b12973

[ -f "$R/params.npz" ] || "${LOCK[@]}" containers/run.sh python $M/train.py
$DEV bash $M/build.sh all

$DEV python3 $M/convert.py --outtype f32
$DEV python3 $M/convert.py --outtype f16
$DEV python3 $M/convert.py --outtype f32 --bug
for q in Q8_0 Q4_0; do
  $DEV $BIN-cpu/bin/llama-quantize $CR/gguf/speedgpt-f16.gguf $CR/gguf/speedgpt-${q,,}.gguf $q 2>&1 | grep -E "size|error" || true
done
ls -l $R/gguf

# the released build has never heard of "speedgpt"
podman run --rm --security-opt label=disable -v learn-jax-cache:/cache:ro -v "$repo":/course:ro "$STOCK" \
  -m $CR/gguf/speedgpt-f32.gguf 2>&1 | grep -E "architecture|error" | head -5 > $R/stock.txt || true
cat $R/stock.txt

mkdir -p $R/llama
dump() {  # name backend(cpu|vulkan) gguf mode setting [taps]
  local ngl=0; [ "$2" = vulkan ] && ngl=99
  local env=(); if [ -n "${6:-}" ]; then $DEV mkdir -p $CR/llama/taps-$1; env=(env DUMP_TENSORS=$CR/llama/taps-$1); fi
  $DEV "${env[@]}" $BIN-$2/bin/dump-logits $CR/gguf/speedgpt-$3.gguf $CR/probe.i32 $CR/llama/$1.f32 $4 $ngl $5 2>&1 \
    | grep -E "^dump-logits|error|failed"
}
dump cpu-f32-prefill        cpu f32  prefill default
dump cpu-f32-step           cpu f32  step    default
dump cpu-f32-precise        cpu f32  prefill precise taps
dump cpu-f32-precise-step   cpu f32  step    precise
dump cpu-f16                cpu f16  prefill default
dump cpu-q8_0               cpu q8_0 prefill default
dump cpu-q4_0               cpu q4_0 prefill default
dump cpu-bug                cpu f32-bug prefill precise taps
"${LOCK[@]}" bash -c "$(declare -f dump); DEV=$DEV; CR=$CR; BIN=$BIN
  dump vulkan-f32-prefill   vulkan f32  prefill default
  dump vulkan-f32-step      vulkan f32  step    default
  dump vulkan-f32-precise   vulkan f32  prefill precise
  dump vulkan-q8_0          vulkan q8_0 prefill default"

# speed: prompt processing (pp256) and generation (tg128), CPU vs Vulkan, f32 vs Q8_0
"${LOCK[@]}" bash -c "
  for b in cpu vulkan; do ngl=0; [ \$b = vulkan ] && ngl=99
    for q in f32 q8_0; do
      $DEV $BIN-\$b/bin/llama-bench -m $CR/gguf/speedgpt-\$q.gguf -ngl \$ngl -p 256 -n 128 -r 3 -o jsonl 2>/dev/null \
        | sed \"s/^{/{\\\"backend\\\": \\\"\$b\\\", \\\"quant\\\": \\\"\$q\\\", /\"
    done
  done" > $R/bench.jsonl
cat $R/bench.jsonl | cut -c1-160

# a sample from the served model, by llama.cpp alone (prompt: a detective-story opening)
$DEV $BIN-cpu/bin/llama-completion -m $CR/gguf/speedgpt-q8_0.gguf -p "Holmes looked up from the letter and said" \
  -n 80 --temp 0.8 --top-k 40 -s 54 -no-cnv --no-display-prompt 2>/dev/null > $R/sample.txt || true
echo "sample: $(head -c 300 $R/sample.txt)"

JAX_PLATFORMS=cpu containers/run.sh python $M/compare.py
