#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
CONFIG="${CONFIG:-Release}"
ULT_CUDA_ARCH="${ULT_CUDA_ARCH:-86}"
ULT_PTXAS_VERBOSE="${ULT_PTXAS_VERBOSE:-OFF}"
JOBS="${JOBS:-$(nproc)}"
CMAKE_BIN="${CMAKE:-cmake}"
NVCC_BIN="${CUDACXX:-nvcc}"

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "$BUILD_DIR"
fi

if command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
fi

if [[ "$ULT_CUDA_ARCH" == *61* ]] && command -v "$NVCC_BIN" >/dev/null 2>&1; then
    NVCC_MAJOR="$("$NVCC_BIN" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n1)"
    if [[ -n "$NVCC_MAJOR" && "$NVCC_MAJOR" -ge 13 ]]; then
        echo "[ULT AOT] WARNING: nvcc $NVCC_MAJOR dropped sm_61 support; use CUDA 12.x (CUDACXX=.../cuda-12.8/bin/nvcc) for ULT_CUDA_ARCH=61." >&2
    fi
fi

echo "[ULT AOT] Configuring CMake ($CONFIG, sm_$ULT_CUDA_ARCH) in $BUILD_DIR ..."
CMAKE_ARGS=(
    -S "$REPO_ROOT" -B "$BUILD_DIR" -G "$GENERATOR"
    -DCMAKE_BUILD_TYPE="$CONFIG"
    -DULT_CUDA_ARCH="$ULT_CUDA_ARCH"
    -DULT_PTXAS_VERBOSE="$ULT_PTXAS_VERBOSE"
)
if [[ -n "${CMAKE_CUDA_HOST_COMPILER:-}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_CUDA_HOST_COMPILER=$CMAKE_CUDA_HOST_COMPILER")
fi
"$CMAKE_BIN" "${CMAKE_ARGS[@]}"

echo "[ULT AOT] Building all targets with $JOBS jobs ..."
"$CMAKE_BIN" --build "$BUILD_DIR" -j"$JOBS"

echo "[ULT AOT] Running CTest ..."
ctest --test-dir "$BUILD_DIR" --output-on-failure -V

echo "[ULT AOT] Build and tests succeeded!"
