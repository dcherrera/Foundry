#!/bin/sh
# Parse CUDA kernel files with Homebrew clang on a machine without the CUDA SDK (syntax and
# types only, sm_37 device side). The PTX itself is built by cuda_kernels/Makefile with nvcc.
# Usage: sh cuda_kernels/mac_check/check.sh file.cu ... (default: every .cu)
set -eu
D=$(cd "$(dirname "$0")" && pwd)
CLANG=${CLANG:-/opt/homebrew/opt/llvm/bin/clang}
cd "$D/.."
[ $# -gt 0 ] || set -- *.cu
rc=0
for f in "$@"; do
    "$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_37 -nocudainc -nocudalib \
        -fsyntax-only -isysroot "$(xcrun --show-sdk-path 2>/dev/null)" -Wall -Wno-unknown-cuda-version -I"$D" -include "$D/prelude.h" "$f" \
        || { echo "check: $f FAILED"; rc=1; }
done
exit $rc
