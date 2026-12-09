#!/usr/bin/env bash
# Qwen4-35B-A3B (Unsloth's UD-Q4_K_XL GGUF) on llama.cpp's Vulkan server: Module 56's setup.
#
#   modules/56-llamacpp-qwen4/serve.sh download          # ~37 GB into learn-jax-cache:/cache/gguf/qwen4 (once)
#   modules/56-llamacpp-qwen4/serve.sh download-engram [Q8_0|Q5_1|BF16]   # a more precise engram table (§10)
#   ENGRAM=Q8_0 modules/56-llamacpp-qwen4/serve.sh ...  # serve with that table instead of the bundled IQ4_NL one
#   modules/56-llamacpp-qwen4/serve.sh                   # serve on http://127.0.0.1:8080 in the foreground
#   modules/56-llamacpp-qwen4/serve.sh --detach [--name N] [--port P] [-- extra llama-server flags]
#   modules/56-llamacpp-qwen4/serve.sh stop
#
# Default flags (the lesson explains each): the engram table (per_layer_token_embd, 10.7 GiB) memory-mapped and
# read lazily on the CPU; 32k context; every layer on the GPU except the routed experts of the first NCMOE layers
# (default 41 = all of them), which stay in system RAM; MTP speculative decoding; Qwen's recommended
# thinking-mode sampling as the server default.
#
# Placement is explicit on purpose: --fit (automatic placement) gives up as soon as -ot is set ("tensor_buft_overrides
# already set by user, abort") and then puts EVERY layer on the GPU, which filled this 16 GB card to 15.7 GB. Lower
# NCMOE a step at a time and watch VRAM. A watchdog stops the server if VRAM in use passes VRAM_LIMIT_MIB (14000),
# because this card also drives the display and a full card can hang the desktop.
# Extra flags after `--` are appended, so later flags override (e.g. `-- -c 131072 --reasoning off`).
# Run it under the GPU lock (flock /tmp/learn-jax-gpu.lock) when other GPU jobs might start.
set -euo pipefail
# BACKEND=vulkan (default, Mesa RADV, 0.9 GB image) or rocm (HIP, needs /dev/kfd, ~23 GB image): the same build.
# BACKEND=hip: the same b12973 source compiled here for gfx1102 with ROCm 10.1 (make build-llamacpp-hip), run in the
# rocm/pytorch image; unlike the rocm image, its MTP drafts are accepted (Module 56, section 6).
ENTRY=()
case "${BACKEND:-vulkan}" in
  vulkan) IMAGE="ghcr.io/ggml-org/llama.cpp:server-vulkan-b12973@sha256:985b6e9a41dcf9cfd26f5f685ce44e7f53d6cdf94de975f7f800d64c898a8a31"
          DEVICES=(--device /dev/dri) ;;
  rocm)   IMAGE="ghcr.io/ggml-org/llama.cpp:server-rocm-b12973@sha256:ed9cb3e1e9cbcab66c93a513677e7140e873222e0fc6a39d94ef7bea92a92a6c"
          DEVICES=(--device /dev/kfd --device /dev/dri) ;;
  hip)    IMAGE="docker.io/rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0"
          DEVICES=(--device /dev/kfd --device /dev/dri)
          # LLAMA_TAG picks the build (make build-llamacpp-hip LLAMA_TAG=...); the MODEL_SET files need b13077+
          LT=${LLAMA_TAG:-b12973}; [ -n "${MODEL_SET:-}" ] && LT=${LLAMA_TAG:-b13097}
          ENTRY=(--entrypoint /cache/llama.cpp/build-hip-$LT/run-server.sh)
          hb=$(podman volume inspect learn-jax-cache -f '{{.Mountpoint}}' 2>/dev/null)/llama.cpp/build-hip-$LT/run-server.sh
          [[ "${1:-}" == download* || "${1:-}" == stop || -x "$hb" ]] || {
            echo "no native HIP build for $LT: make build-llamacpp-hip LLAMA_TAG=$LT" >&2; exit 2; } ;;
  *) echo "BACKEND must be vulkan, rocm or hip" >&2; exit 2 ;;
esac
REPO=unsloth/Qwen4-35B-A3B-GGUF
QUANT=UD-Q4_K_XL
D=/cache/gguf/qwen4
# MODEL=/cache/... serves another GGUF with the same placement (Module 61 serves looped copies this way)
MODEL=${MODEL:-$D/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf}
MMPROJ=$D/mmproj-BF16.gguf
# MODEL_SET=abl-q3: SC117/Qwen4-35B-A3B-abliterated-UD-GGUF, UD-Q3_K_XL (19.4 GB weights + the 11.5 GB IQ4_NL engram
# shard, same architecture and placement; "research only" per its card). Its MTP layer was grafted on 2026-12-07 and
# needs llama.cpp b13077+, so it runs on LLAMA_TAG b13097 by default. `serve.sh download-abl` fetches it.
# (Also measured on 2026-12-09 and dropped: their GSQ-RCO IQ3_XXS, 15.5 GB: prompts +14%, generation -2%,
# perplexity 6.18 vs 5.82 on the same text, no vision tower.)
ABL_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF; ABL_REV=a12118c9f9bdc8eb20f02122acd881a3762b2abe
ABL=/cache/gguf/qwen4-abl
PLE=()
case "${MODEL_SET:-}" in
  "") ;;
  abl-q3)  MODEL=$ABL/UD-Q3_K_XL/Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf
           MMPROJ=$ABL/mmproj-BF16.gguf ;;
  *) echo "MODEL_SET must be abl-q3 (or unset for Unsloth's Q4)" >&2; exit 2 ;;
esac
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../.." && pwd)"

name=learn-jax-qwen4; port=8080; detach=0
case "${1:-}" in
  download)
    exec "$repo/containers/run.sh" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$REPO', allow_patterns=['$QUANT/*', 'mmproj-BF16.gguf', 'README.md', 'LICENSE'], local_dir='$D'))" ;;
  download-engram)
    # Unsloth's engram/ folder holds the same table at other precisions (21.8 GB Q8_0, 15.4 GB Q5_1, 41 GB BF16)
    T=${2:-Q8_0}
    case "$T" in Q8_0|Q5_1|BF16|IQ4_NL) ;; *) echo "table type must be Q8_0, Q5_1, BF16 or IQ4_NL" >&2; exit 2 ;; esac
    exec "$repo/containers/run.sh" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$REPO', allow_patterns=['engram/*-$T.gguf_file', 'engram/README.md'], local_dir='$D'))" ;;
  download-abl)
    # ~31.8 GB: both UD-Q3_K_XL shards and the vision tower, at the revision the sweep measured
    exec "$repo/containers/run.sh" python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('$ABL_REPO', revision='$ABL_REV', local_dir='$ABL',
      allow_patterns=['UD-Q3_K_XL/*', 'mmproj-BF16.gguf', 'README.md', 'SHA256SUMS.txt']))" ;;
  stop) podman rm -f "$name" >/dev/null 2>&1 && echo stopped || echo "not running"; exit 0 ;;
esac
while [ $# -gt 0 ]; do
  case "$1" in
    --detach) detach=1 ;;
    --name) name="$2"; shift ;;
    --port) port="$2"; shift ;;
    --) shift; break ;;
    *) echo "unknown option $1 (extra llama-server flags go after --)" >&2; exit 2 ;;
  esac
  shift
done

OD=/sys/class/drm/card1/device/pp_od_clk_voltage
off=$(tail -1 "$OD")
[[ "$off" == "-100mV" ]] || { echo "ABORT: GPU undervolt offset is $off, not -100mV (reapply it first)" >&2; exit 2; }
# Memory clock: 1200 MHz (stock 1125) makes generation ~7% faster (Module 56 §11, measured 2026-12-07). Like the
# undervolt it resets on reboot. Stock is only slower, not riskier, so a mismatch warns; REQUIRE_MCLK=1 aborts.
# EXPECT_MCLK sets the expected value.
mclk=$(awk '/^OD_MCLK:/{f=1; next} f && /^1:/{gsub(/[^0-9]/, "", $2); print $2; exit}' "$OD")
if [[ "$mclk" != "${EXPECT_MCLK:-1200}" ]]; then
  echo "WARNING: GPU memory clock is ${mclk:-unknown} MHz, not ${EXPECT_MCLK:-1200} MHz (generation ~7% slower). Reapply both:" >&2
  echo "  echo \"vo -100\" | sudo tee $OD && echo \"m 1 ${EXPECT_MCLK:-1200}\" | sudo tee $OD && echo c | sudo tee $OD" >&2
  [[ "${REQUIRE_MCLK:-0}" == 1 ]] && { echo "ABORT: REQUIRE_MCLK=1" >&2; exit 2; }
fi

run=(podman run --rm --name "$name" "${DEVICES[@]}" --security-opt label=disable --group-add keep-groups
     -p "127.0.0.1:${port}:8080" -v learn-jax-cache:/cache:ro "${ENTRY[@]}")
[ "$detach" = 1 ] && run+=(-d)
# SERVE_ENV="NAME=value ..." sets environment variables inside the container (e.g. ROCBLAS_USE_HIPBLASLT=1)
for kv in ${SERVE_ENV:-}; do run+=(-e "$kv"); done
# UBATCH=1024 processes prompts in batches of 1024 tokens instead of 512: with experts in system RAM, llama.cpp copies
# them to the GPU for each prompt batch, so bigger batches spread that copy (Module 56 §6: +35% prompt speed on
# BACKEND=hip, +0.3 GB VRAM; 2048 crossed the 14 GB watchdog). make qwen4-up passes UBATCH and NCMOE (defaults 512
# and 30, chosen for VRAM margin: see the table in the Makefile).
UB=(); [ -n "${UBATCH:-}" ] && UB=(-ub "$UBATCH")
# KV=q8_0 stores the KV cache in 8 bits: about half the VRAM per token of context (only the 10 attention layers keep
# one). Measured with MODEL_SET=abl-q3: 128k at q8_0 peaks 0.65 GB above 64k at f16, generation -5%.
KVQ=(); [ -n "${KV:-}" ] && KVQ=(-ctk "$KV" -ctv "$KV")
# MTP=0 turns speculative decoding off (a later --spec-type flag does not reliably override it)
SPEC=(--spec-type draft-mtp --spec-draft-n-max 2); [ "${MTP:-1}" = 0 ] && SPEC=()
# ENGRAM=Q8_0|Q5_1|BF16 loads that table with --ple in place of the IQ4_NL one bundled in the second file.
# It stays in system RAM either way (-ot below), so it costs RAM and disk, not VRAM or speed.
if [ -n "${ENGRAM:-}" ] && [ "${ENGRAM}" != IQ4_NL ]; then
  f="engram/Qwen4-35B-A3B-engram-${ENGRAM}.gguf_file"
  host=$(podman volume inspect learn-jax-cache -f '{{.Mountpoint}}')/gguf/qwen4/$f
  [ -s "$host" ] || { echo "no $f: run '$0 download-engram $ENGRAM' (or make qwen4-download-engram) first" >&2; exit 2; }
  PLE=(--ple "$D/$f")
fi
podman rm -f "$name" >/dev/null 2>&1 || true
# watchdog: poll VRAM every 0.5 s while the container exists; kill it above the limit
( limit=${VRAM_LIMIT_MIB:-14000}; sleep 2
  while podman container exists "$name" 2>/dev/null; do
    used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
    if (( used > limit )); then
      echo "serve.sh watchdog: VRAM ${used} MiB > ${limit} MiB, stopping $name" >&2
      podman rm -f -t 0 "$name" >/dev/null 2>&1; break
    fi
    sleep 0.5
  done ) </dev/null >/dev/null 2>>"${TMPDIR:-/tmp}/serve-qwen4-watchdog.log" &
"${run[@]}" "$IMAGE" --host 0.0.0.0 --port 8080 \
  -m "$MODEL" --mmproj "$MMPROJ" --alias qwen4-35b-a3b --jinja --metrics \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -c "${CTX:-32768}" --fit off -ngl 999 --n-cpu-moe "${NCMOE:-41}" \
  "${SPEC[@]}" "${PLE[@]}" "${UB[@]}" "${KVQ[@]}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  "$@"
