#!/usr/bin/env bash
# Perplexity of the Qwen4 files serve.sh can load, on the same 12,288 tokens of held-out WikiText-103 that
# engram_kld.sh scores (24 chunks of 512): a quick, like-for-like quality check of a quantization before making it
# the daily driver. Lower is better; it measures how well each file predicts ordinary text, not its answers.
#   flock /tmp/learn-jax-gpu.lock modules/56-llamacpp-qwen4/ppl_models.sh [q4|abl-q3|gsq-iq3 ...]   (~4 min each)
# Native HIP build b13097, the same placement as serve.sh for each file, and the same VRAM watchdog.
# Writes runs/56-llamacpp-qwen4/ppl/<name>.txt.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
IMAGE=docker.io/rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
B=/cache/llama.cpp/build-hip-b13097
OUT=runs/56-llamacpp-qwen4/ppl; mkdir -p "$OUT"
[ -s runs/56-llamacpp-qwen4/engram/wiki.txt ] || { echo "no wiki.txt: run engram_kld.sh once (it writes it)" >&2; exit 2; }
name=learn-jax-ppl
watch() {  # kill the container if VRAM in use passes 14,000 MiB
  ( sleep 3; while podman container exists $name 2>/dev/null; do
      used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
      (( used > 14000 )) && { echo "watchdog: VRAM $used MiB, stopping" >&2; podman rm -f -t 0 $name >/dev/null; break; }
      sleep 0.5; done ) </dev/null >/dev/null 2>&1 &
}
for m in "${@:-q4 abl-q3 gsq-iq3}"; do
  for m in $m; do
    case $m in
      q4)      args=(-m /cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --n-cpu-moe 32) ;;
      abl-q3)  args=(-m /cache/gguf/qwen4-abl/UD-Q3_K_XL/Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf
                     --n-cpu-moe 29) ;;
      gsq-iq3) args=(-m /cache/gguf/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf
                     --ple /cache/gguf/qwen4-gsq/Qwen4-35B-A3B-engram-IQ4_NL.gguf --n-cpu-moe 27) ;;
      *) echo "unknown file $m (q4, abl-q3 or gsq-iq3)" >&2; exit 2 ;;
    esac
    watch
    podman run --rm --name $name --device /dev/kfd --device /dev/dri --security-opt label=disable \
      --group-add keep-groups -v "$repo":/course:ro -v learn-jax-cache:/cache:ro --entrypoint $B/run.sh "$IMAGE" \
      $B/bin/llama-perplexity "${args[@]}" -f /course/runs/56-llamacpp-qwen4/engram/wiki.txt -c 512 --chunks 24 \
      -ngl 999 -ot per_layer_token_embd=CPU --fit off --load-mode mmap --lazy-mode on > "$OUT/$m.txt" 2>&1 || true
    echo "$m: $(grep -E "Final estimate" "$OUT/$m.txt" || tail -2 "$OUT/$m.txt")"
  done
done
