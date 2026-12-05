#!/usr/bin/env bash
# Run a command in the llama.cpp build container (Module 54): repo at /course, cache volume at /cache,
# /dev/dri passed through so Vulkan builds can run on the RX 7600 XT. No ROCm needed.
#   containers/llamacpp-dev.sh bash modules/54-llamacpp-arch/build.sh
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
image=localhost/learn-jax-llamacpp-dev
podman image exists "$image" || { echo "no $image: make build-llamacpp-dev" >&2; exit 2; }
args=(--rm); [[ -t 0 && -t 1 ]] && args+=(-it)
[[ -n "${LEARNJAX_SOLUTIONS:-}" ]] && args+=(-e "LEARNJAX_SOLUTIONS=$LEARNJAX_SOLUTIONS")
exec podman run "${args[@]}" --device /dev/dri --security-opt label=disable --group-add keep-groups \
  -v "$repo":/course -v learn-jax-cache:/cache -w /course "$image" "$@"
