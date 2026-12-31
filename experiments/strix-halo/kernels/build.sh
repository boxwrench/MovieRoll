#!/bin/bash
# build.sh SOURCE.hip OUTPUT.co : compile a kernel for Strix Halo. SDK is the _rocm_sdk_core folder of the Python environment.
set -euo pipefail
"$SDK/lib/llvm/bin/clang++" -x hip --offload-arch="${ARCH:-gfx1151}" --offload-device-only --no-gpu-bundle-output -O3 \
    --rocm-path="$SDK" --rocm-device-lib-path="$SDK/lib/llvm/amdgcn/bitcode" -o "$2" "$1"
