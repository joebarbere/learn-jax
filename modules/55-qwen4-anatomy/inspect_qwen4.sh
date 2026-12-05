#!/usr/bin/env bash
# Watch the real Qwen4-35B-A3B work: run one long prompt through it and save what its routers and gates decided.
#   modules/55-qwen4-anatomy/inspect_qwen4.sh        (~3 min; needs Module 54's build and Module 56's download)
#
# Uses Module 54's dump-logits (llama.cpp b12973, which knows qwen4exp) on the CPU (n_gpu_layers 0: the 35 GB of
# weights are memory-mapped, so this needs RAM for the page cache, not VRAM). Captured, by llama.cpp's own names
# (ARCHITECTURE.md lists them):
#   ffn_moe_topk-L         the 8 experts each token was routed to, in every layer
#   ffn_moe_weights_norm-L their renormalized weights
#   hc_inject-L            each block's 4 per-stream write logits (twice per layer: mixer, then MoE)
#   ple_gate               the engram gate, per token and stream (layer 1)
#   indexer_top_k-L        the 4-token blocks each attention layer kept, per query
# Writes runs/55-qwen4-anatomy/inspect/{tokens.i32, last.f32, taps/}. Two prompts: a 4.3k-token scene from
# Shakespeare (Module 56's prompt.txt; long enough that the indexer must choose), and a short sentence for the
# per-token gate plots.
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$repo"
DEV=containers/llamacpp-dev.sh
BIN=/cache/llama.cpp/m54/build-cpu/bin
MODEL=/cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=runs/55-qwen4-anatomy/inspect; COUT=/course/$OUT
NAMES="ffn_moe_topk-,ffn_moe_weights_norm-,hc_inject-,ple_gate-,indexer_top_k-"
mkdir -p "$OUT"

run() {  # name, prompt file
  local d=$COUT/$1
  $DEV bash -c "mkdir -p $d/taps
    $BIN/llama-tokenize -m $MODEL -f $2 --ids --log-disable 2>/dev/null | tr -d '[] ' | tr ',' '\n' > $d/tokens.txt
    python3 -c \"import numpy as np; np.loadtxt('$d/tokens.txt', dtype=np.int32, ndmin=1).astype('<i4').tofile('$d/tokens.i32')\"
    $BIN/llama-tokenize -m $MODEL -f $2 --log-disable 2>/dev/null | sed -n \"s/^ *[0-9]* -> '\\(.*\\)'\$/\\1/p\" > $d/pieces.txt
    DUMP_NAMES=$NAMES DUMP_TENSORS=$d/taps $BIN/dump-logits $MODEL $d/tokens.i32 $d/last.f32 last 0 default 2>&1 | grep -E '^dump|error'"
  echo "$1: $(wc -l < "$OUT/$1/tokens.txt") tokens, $(wc -l < "$OUT/$1/taps/index.txt") tensors"
}

run long /course/modules/56-llamacpp-qwen4/prompt.txt
printf '%s' "Sherlock Holmes lit his pipe, and Doctor Watson opened the letter from Scotland Yard." > "$OUT/short.txt"
run short /course/$OUT/short.txt
