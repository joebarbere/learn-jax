#!/usr/bin/env bash
# Serve one GGUF file from the repo or the cache on http://127.0.0.1:${PORT:-8083} (llama.cpp b12973, Vulkan), wait
# until it answers, and leave it running:  modules/60-model-management/serve_gguf.sh /course/runs/.../model.gguf
#                                           modules/60-model-management/serve_gguf.sh stop
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
NAME=learn-jax-gguf; PORT=${PORT:-8083}
[ "${1:-}" = stop ] && { podman rm -f "$NAME" >/dev/null 2>&1 || true; exit 0; }
podman rm -f "$NAME" >/dev/null 2>&1 || true
podman run -d --name "$NAME" --device /dev/dri --security-opt label=disable --group-add keep-groups \
  -p "127.0.0.1:$PORT:8080" -v "$repo":/course:ro -v learn-jax-cache:/cache:ro \
  ghcr.io/ggml-org/llama.cpp:server-vulkan-b12973@sha256:985b6e9a41dcf9cfd26f5f685ce44e7f53d6cdf94de975f7f800d64c898a8a31 \
  --host 0.0.0.0 --port 8080 -m "$1" -ngl 999 -c 4096 --jinja --metrics -np 1 "${@:2}" >/dev/null
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && exit 0; sleep 1; done
podman logs --tail 20 "$NAME" >&2; exit 1
