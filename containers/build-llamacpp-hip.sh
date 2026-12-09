#!/usr/bin/env bash
# Build llama.cpp for HIP/ROCm, compiled natively for this card (gfx1102), with the ROCm 10.1 SDK that the
# rocm/pytorch base image (the PyTorch course image's base, already on disk) ships as pip packages. Module 56.
#
#   make build-llamacpp-hip                    (~5 min; writes learn-jax-cache:/cache/llama.cpp/build-hip-b12973)
#   make build-llamacpp-hip LLAMA_TAG=b13097   (another release: cloned into the cache once, built to build-hip-b13097)
#
# Why: ggml-org's server-rocm-b12973 image runs Qwen4's main model correctly, but its multi-token-prediction drafts
# are never accepted (0 of 1,014), so MTP makes it slower. This native build accepts about two thirds of drafts
# (Module 56, section 6). The b12973 source is the tree Module 54 cloned into the cache (commit 59b716523); other
# tags are cloned here (git runs on the host: the build image has none). b13097 is the first one tested with the
# abliterated Qwen4 files in serve.sh's MODEL_SET=abl, whose grafted MTP layer needs b13077 or later.
# The build also writes run-server.sh, the entry point serve.sh BACKEND=hip uses: it puts the SDK's libraries on
# LD_LIBRARY_PATH and runs llama-server.
set -euo pipefail
IMAGE=docker.io/rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0
TAG=${LLAMA_TAG:-b12973}
[[ "$TAG" =~ ^b[0-9]+$ ]] || { echo "LLAMA_TAG must look like b13097" >&2; exit 2; }
podman image exists "$IMAGE" || { echo "no $IMAGE (pulled by make build-torch, ~25 GB): podman pull $IMAGE" >&2; exit 2; }
host_src=$(podman volume inspect learn-jax-cache -f '{{.Mountpoint}}')/llama.cpp/$TAG
if [ "$TAG" != b12973 ] && [ ! -f "$host_src/CMakeLists.txt" ]; then
  git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp.git "$host_src"
  echo "cloned $TAG at $(git -C "$host_src" rev-parse --short=9 HEAD)"
fi
exec podman run --rm --security-opt label=disable -v learn-jax-cache:/cache -e TAG="$TAG" "$IMAGE" bash -c '
set -euo pipefail
SRC=/cache/llama.cpp/$TAG OUT=/cache/llama.cpp/build-hip-$TAG
[ -f $SRC/CMakeLists.txt ] || { echo "no llama.cpp source at $SRC: build Module 54 first (make build-llamacpp-dev, then its build.sh)" >&2; exit 2; }
R=$(python3 -c "import _rocm_sdk_devel, os; print(os.path.dirname(_rocm_sdk_devel.__file__))")
C=$(python3 -c "import _rocm_sdk_core, os; print(os.path.dirname(_rocm_sdk_core.__file__))")
export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:$R/lib/llvm/bin:$PATH
pip install -q "cmake>=3.28,<5" 2>&1 | grep -v "Running pip as" || true
cmake -S $SRC -B $OUT -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1102 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$R -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON \
  -DGGML_NATIVE=OFF > $OUT.cmake.log 2>&1 || { tail -20 $OUT.cmake.log; exit 1; }
cmake --build $OUT -j "$(nproc)" --target llama-server llama-cli llama-perplexity llama-bench test-backend-ops 2>&1 | tail -2
cat > $OUT/run.sh <<EOS
#!/usr/bin/env bash
# run a binary of this build inside the rocm/pytorch image: its ROCm SDK libraries are pip packages, not /opt/rocm
export LD_LIBRARY_PATH=$R/lib:$C/lib:$OUT/bin\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
exec "\$@"
EOS
cat > $OUT/run-server.sh <<EOS
#!/usr/bin/env bash
exec $OUT/run.sh $OUT/bin/llama-server "\$@"
EOS
chmod +x $OUT/run.sh $OUT/run-server.sh
echo "built $OUT ($(ls $OUT/bin | wc -l) files in bin/)"
'
