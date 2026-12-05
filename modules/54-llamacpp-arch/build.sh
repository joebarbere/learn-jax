#!/usr/bin/env bash
# Build llama.cpp b12973 with Module 54's speedgpt architecture, inside the llama.cpp dev container:
#   containers/llamacpp-dev.sh bash modules/54-llamacpp-arch/build.sh [cpu|vulkan|all]   (default all)
# Source: /cache/llama.cpp/b12973 (pristine, cloned once) -> /cache/llama.cpp/m54 (patched copy).
# Binaries: /cache/llama.cpp/m54/build-{cpu,vulkan}/bin. ccache makes a rebuild after editing speedgpt.cpp quick.
set -euo pipefail
TAG=b12973; COMMIT=59b716523
HERE=/course/modules/54-llamacpp-arch
SRC=/cache/llama.cpp/$TAG; WORK=/cache/llama.cpp/m54
if [ ! -d "$SRC/.git" ]; then
  git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
[ "$(git -C "$SRC" rev-parse --short=9 HEAD)" = "$COMMIT" ] || { echo "unexpected commit in $SRC"; exit 1; }
# Refresh the patched copy only when the patch changed, so ccache and cmake keep their state.
if ! cmp -s "$HERE/speedgpt.patch" "$WORK/.applied.patch" 2>/dev/null; then
  mkdir -p "$WORK"
  find "$WORK" -mindepth 1 -maxdepth 1 ! -name 'build-*' -exec rm -rf {} +
  cp -a "$SRC/." "$WORK/"
  git -C "$WORK" apply "$HERE/speedgpt.patch"
  cp "$HERE/speedgpt.patch" "$WORK/.applied.patch"
  echo "patched $WORK"
fi
TARGETS="llama-cli llama-completion llama-server llama-bench llama-quantize llama-perplexity llama-eval-callback llama-tokenize"
build() {  # name, extra cmake flags
  local B="$WORK/build-$1"; shift
  cmake -S "$WORK" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CCACHE=ON -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF "$@" >/dev/null
  local t0=$SECONDS
  cmake --build "$B" -j"$(nproc)" --target $TARGETS 2>&1 | grep -E "error|warning: unused|FAILED" || true
  [ -x "$B/bin/llama-server" ] || { echo "build $B failed"; exit 1; }
  # the logit dumper (this module's own tool), linked against the build's libllama
  g++ -O2 -std=c++17 "$HERE/dump_logits.cpp" -I"$WORK/include" -I"$WORK/ggml/include" \
    -L"$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$B/bin" -o "$B/bin/dump-logits"
  echo "built $B in $((SECONDS - t0)) s"
}
case "${1:-all}" in
  cpu)    build cpu -DGGML_VULKAN=OFF ;;
  vulkan) build vulkan -DGGML_VULKAN=ON ;;
  all)    build cpu -DGGML_VULKAN=OFF; build vulkan -DGGML_VULKAN=ON ;;
esac
