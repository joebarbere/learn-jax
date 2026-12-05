#!/usr/bin/env bash
# Module 57's measurements (~40 min): Module 20's LoRA and Module 27's 9B QLoRA, each with PEFT and with Unsloth,
# in the learn-jax-unsloth image (make build-unsloth), one process per run, under the GPU lock.
#   modules/57-unsloth/run_all.sh
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
RUN=(flock /tmp/learn-jax-gpu.lock env IMAGE=localhost/learn-jax-unsloth containers/run.sh python)
for impl in peft unsloth; do "${RUN[@]}" modules/57-unsloth/bench_lora.py --impl $impl 2>&1 | grep -E '^\{|Error|error' | tail -3; done
for impl in peft unsloth; do "${RUN[@]}" modules/57-unsloth/bench_qlora.py --impl $impl 2>&1 | grep -E '^step|^\{|Error|error' | tail -6; done
