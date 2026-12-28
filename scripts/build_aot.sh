#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
CONFIG="${CONFIG:-Release}"
ULT_CUDA_ARCH="${ULT_CUDA_ARCH:-86}"
ULT_PTXAS_VERBOSE="${ULT_PTXAS_VERBOSE:-OFF}"
JOBS="${JOBS:-$(nproc)}"

if [[ "${1:-}" == "--clean" ]]; then
    rm -rf "$BUILD_DIR"
fi

if command -v ninja >/dev/null 2>&1; then
    GENERATOR="Ninja"
else
    GENERATOR="Unix Makefiles"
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
cmake "${CMAKE_ARGS[@]}"

echo "[ULT AOT] Building all targets with $JOBS jobs ..."
cmake --build "$BUILD_DIR" -j"$JOBS"

echo "[ULT AOT] Running CTest ..."
ctest --test-dir "$BUILD_DIR" --output-on-failure -V

echo "[ULT AOT] Build and tests succeeded!"
