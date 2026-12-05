#!/usr/bin/env bash
# Module 59's measurements, end to end (~40 min). Runs on the host; servers run in containers.
#   flock /tmp/learn-jax-gpu.lock modules/59-workflows/run_all.sh
# 1. Qwen4 (make qwen4-up's settings): tool use with thinking off and on, structured output, batch throughput,
#    receipts through the vision projector.
# 2. Qwen2.5-1.5B-Instruct (Q4_K_M, module 19's llama.cpp image) on :8081 in place of Qwen4: tool use and
#    structured output, for scale.
# 3. Qwen3-Embedding-0.6B on the CPU on :8082 (LM Studio's copy, mounted read-only): searching the course.
# Leaves Qwen4 running at the end, as make qwen4-up would.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
R="python3 modules/59-workflows/run_all.py"
wait_up() { for _ in $(seq 1 180); do curl -sf "$1/health" >/dev/null && return 0; sleep 1; done; echo "no server at $1" >&2; exit 1; }

[ -f runs/59-workflows/receipts/truth.json ] || containers/run.sh env JAX_PLATFORMS=cpu python modules/59-workflows/make_receipts.py
podman container exists learn-jax-qwen4 || NCMOE=29 modules/56-llamacpp-qwen4/serve.sh --detach
wait_up http://127.0.0.1:8080
$R tools  --label qwen4
$R tools  --label qwen4 --thinking
$R orders --label qwen4
$R vision --label qwen4
$R batch  --label qwen4

modules/56-llamacpp-qwen4/serve.sh stop
PORT=8081 containers/llamacpp.sh start vulkan qwen2.5-1.5b-instruct-q4_k_m.gguf
S="--label qwen2.5-1.5b --base http://127.0.0.1:8081 --model qwen2.5-1.5b-instruct-q4_k_m"
$R tools  $S
$R orders $S
$R batch  $S
containers/llamacpp.sh stop

EMB="$HOME/.lmstudio/models/Qwen/Qwen3-Embedding-0.6B-GGUF"
podman rm -f learn-jax-embed >/dev/null 2>&1 || true
podman run -d --rm --name learn-jax-embed -p 127.0.0.1:8082:8080 -v "$EMB":/m:ro --security-opt label=disable \
  ghcr.io/ggml-org/llama.cpp:server-vulkan-b12973@sha256:985b6e9a41dcf9cfd26f5f685ce44e7f53d6cdf94de975f7f800d64c898a8a31 \
  --host 0.0.0.0 --port 8080 -m /m/Qwen3-Embedding-0.6B-Q8_0.gguf --embedding --pooling last -ngl 0 -c 8192 -ub 8192 >/dev/null
wait_up http://127.0.0.1:8082
llm install -e modules/59-workflows/llm-local-embed </dev/null >/dev/null
python3 modules/59-workflows/embed_eval.py
podman rm -f learn-jax-embed >/dev/null

NCMOE=29 modules/56-llamacpp-qwen4/serve.sh --detach
wait_up http://127.0.0.1:8080
echo "all done"
