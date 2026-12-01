#!/usr/bin/env bash
# Build the DeepGEMM-on-ROCm stage probes.
#
# Usage:
#   ./build.sh [arch]   e.g.  ./build.sh gfx1101
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${1:-${ARCH:-gfx1101}}"
STD="-std=c++17"
OPT="-O2"
LDFLAGS="-lamdhip64"

mkdir -p build

echo "==> stage0_probe (naive FP32 GEMM baseline)"
hipcc --offload-arch="$ARCH" $STD $OPT stage0_probe.hip $LDFLAGS -o build/stage0_probe

echo "==> stage1_wmma_probe (WMMA FP16/BF16 GEMM)"
hipcc --offload-arch="$ARCH" $STD $OPT tests/stage1_wmma_probe.hip $LDFLAGS \
      -o build/stage1_wmma_probe

echo "==> stage1_math_probe (DeepGEMM math port smoke test)"
hipcc --offload-arch="$ARCH" $STD $OPT tests/stage1_math_probe.hip $LDFLAGS \
      -o build/stage1_math_probe

echo "==> stage2_bench (tiled WMMA config sweep)"
hipcc --offload-arch="$ARCH" $STD $OPT tests/stage2_bench.hip $LDFLAGS \
      -o build/stage2_bench

echo "==> stage3_fp8_probe (FP8 E4M3 + UE8M0 scales)"
hipcc --offload-arch="$ARCH" $STD $OPT tests/stage3_fp8_probe.hip $LDFLAGS \
      -o build/stage3_fp8_probe

echo
echo "Built binaries:"
ls -1 build/
