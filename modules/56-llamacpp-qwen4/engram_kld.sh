#!/usr/bin/env bash
# Does the engram table's precision matter? Same Qwen4 weights, two tables: the bundled IQ4_NL (11.5 GB, relative
# RMSE 0.076) and the Q8_0 one (21.8 GB, 0.005). llama-perplexity scores held-out WikiText-103 with the Q8_0 table,
# saves its next-token distributions, then scores the same text with IQ4_NL and reports the KL divergence from
# them, token by token, and how often the top token changes. A third run repeats the Q8_0 table against its own
# saved distributions: the noise floor the difference must clear.
#   flock /tmp/learn-jax-gpu.lock modules/56-llamacpp-qwen4/engram_kld.sh       (~15 min)
# Uses Module 54's Vulkan build of llama.cpp b12973 (Qwen4 support, --ple). Same placement as serve.sh (29 layers'
# experts on the CPU) and the same VRAM watchdog. Writes runs/56-llamacpp-qwen4/engram/{q8,iq4}.txt and a ~2 GB
# base-logits file it deletes at the end.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
DEV=containers/llamacpp-dev.sh
BIN=/cache/llama.cpp/m54/build-vulkan/bin
Q=/cache/gguf/qwen4
MODEL=$Q/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=runs/56-llamacpp-qwen4/engram; COUT=/course/$OUT
mkdir -p "$OUT"
[ -s "$(podman volume inspect learn-jax-cache -f '{{.Mountpoint}}')/gguf/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file" ] || {
  echo "the Q8_0 engram table is missing: make qwen4-download-engram (21.8 GB)" >&2; exit 2; }
[ -s "$OUT/wiki.txt" ] || containers/run.sh python -c "
from learnjax.data import wikitext103
text = '\n'.join(wikitext103('validation'))
open('/course/$OUT/wiki.txt', 'w').write(text[:120_000])"

COMMON=(-m $MODEL -f $COUT/wiki.txt -c 512 --chunks 24 -ngl 999 --n-cpu-moe 29 -ot per_layer_token_embd=CPU
        --fit off --load-mode mmap --lazy-mode on)
name=learn-jax-engram-kld
watch() {  # kill the container if VRAM in use passes 14,000 MiB
  ( sleep 3; while podman container exists $name 2>/dev/null; do
      used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
      (( used > 14000 )) && { echo "watchdog: VRAM $used MiB, stopping" >&2; podman rm -f -t 0 $name >/dev/null; break; }
      sleep 0.5; done ) </dev/null >/dev/null 2>&1 &
}
run() {  # label, extra args...
  local label=$1; shift
  watch
  podman run --rm --name $name --device /dev/dri --security-opt label=disable --group-add keep-groups \
    -v "$repo":/course -v learn-jax-cache:/cache -w /course localhost/learn-jax-llamacpp-dev \
    $BIN/llama-perplexity "${COMMON[@]}" "$@" > "$OUT/$label.txt" 2>&1
  grep -E "Final estimate|Mean +KLD|Same top|ln\(PPL" "$OUT/$label.txt" | head -8
}
run q8  --ple $Q/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --kl-divergence-base $COUT/base.kld
run iq4 --kl-divergence-base $COUT/base.kld --kl-divergence
# the noise floor: the Q8_0 table against its own saved run (0 if the backend is deterministic)
run q8-again --ple $Q/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file --kl-divergence-base $COUT/base.kld --kl-divergence
$DEV rm -f $COUT/base.kld
