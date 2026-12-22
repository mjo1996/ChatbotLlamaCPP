#!/usr/bin/env bash
# Build and install llama-cpp-python with SenseNova-Loop (`sensenova_loop`)
# and K2-Horizon (`k2-horizon`) architecture support.
#
# Prebuilt llama-cpp-python wheels bundle a llama.cpp revision that may not
# include these architectures. This script builds llama-cpp-python from source
# against the validated llama.cpp fork revision from ggml-org/llama.cpp PR #32588
# (see the SenseNova-Loop-9B-GGUF model card); that revision also contains
# K2-Horizon support (mainline llama.cpp release b11454).
#
# Usage (inside the project virtualenv):
#   ./scripts/install_llama_cpp_sensenova.sh
#
# Optional environment variables:
#   PYTHON                  Python to install into (default: python)
#   LLAMA_CPP_PYTHON_TAG    llama-cpp-python git tag (default: v0.3.38)
#   LLAMA_CPP_REPO          llama.cpp fork repo (default: blueswhen/llama.cpp)
#   LLAMA_CPP_REV           llama.cpp commit to build (default: validated rev)
#   CMAKE_ARGS              Extra CMake args (default: native CPU release)
#   CMAKE_BUILD_PARALLEL_LEVEL  Parallel build jobs (default: nproc)
#   KEEP_BUILD_DIR=1        Keep the temporary source/build directory

set -euo pipefail

PYTHON="${PYTHON:-python}"
LLAMA_CPP_PYTHON_TAG="${LLAMA_CPP_PYTHON_TAG:-v0.3.38}"
LLAMA_CPP_REPO="${LLAMA_CPP_REPO:-blueswhen/llama.cpp}"
LLAMA_CPP_REV="${LLAMA_CPP_REV:-2683845da0871e81a689fd8609a2c0458f5b5777}"
CMAKE_ARGS="${CMAKE_ARGS:--DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release}"
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc 2>/dev/null || echo 4)}"

if ! command -v git >/dev/null 2>&1; then
    echo "Error: git is required to build llama-cpp-python." >&2
    exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required to download the llama.cpp revision." >&2
    exit 1
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/llama-cpp-sensenova.XXXXXX")"
if [[ "${KEEP_BUILD_DIR:-0}" != "1" ]]; then
    trap 'rm -rf "$WORK_DIR"' EXIT
fi

echo "Building llama-cpp-python ${LLAMA_CPP_PYTHON_TAG} against ${LLAMA_CPP_REPO}@${LLAMA_CPP_REV}"
echo "Work directory: ${WORK_DIR}"

git clone --depth 1 --branch "${LLAMA_CPP_PYTHON_TAG}" \
    https://github.com/abetlen/llama-cpp-python.git \
    "${WORK_DIR}/llama-cpp-python"

mkdir -p "${WORK_DIR}/llama.cpp"
curl -fL --retry 3 \
    "https://codeload.github.com/${LLAMA_CPP_REPO}/tar.gz/${LLAMA_CPP_REV}" \
    -o "${WORK_DIR}/llama.cpp.tar.gz"
tar -xzf "${WORK_DIR}/llama.cpp.tar.gz" --strip-components=1 -C "${WORK_DIR}/llama.cpp"

if ! grep -q "sensenova_loop" "${WORK_DIR}/llama.cpp/src/llama-arch.cpp"; then
    echo "Error: ${LLAMA_CPP_REPO}@${LLAMA_CPP_REV} does not include sensenova_loop support." >&2
    exit 1
fi
if ! grep -q "k2-horizon" "${WORK_DIR}/llama.cpp/src/llama-arch.cpp"; then
    echo "Error: ${LLAMA_CPP_REPO}@${LLAMA_CPP_REV} does not include K2-Horizon support." >&2
    exit 1
fi

rm -rf "${WORK_DIR}/llama-cpp-python/vendor/llama.cpp"
mv "${WORK_DIR}/llama.cpp" "${WORK_DIR}/llama-cpp-python/vendor/llama.cpp"

"${PYTHON}" -m pip install --quiet cmake ninja "scikit-build-core>=0.9.2"

CMAKE_ARGS="${CMAKE_ARGS}" \
CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL}" \
    "${PYTHON}" -m pip install --force-reinstall --no-deps \
    "${WORK_DIR}/llama-cpp-python"

echo
echo "Installed llama-cpp-python with sensenova_loop and k2-horizon support."
echo "Verify with:"
echo "  ${PYTHON} -c \"from llama_cpp import Llama; print('ok')\""
