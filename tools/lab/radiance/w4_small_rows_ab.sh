#!/usr/bin/env bash
# RUM26 S3a: build and run w4_small_rows_ab.hip (private W4 small-row GEMV vs the owned OutputLane row kernel) for one card.
#   w4_small_rows_ab.sh ARCH OUT_DIR [-- extra w4_small_rows_ab args]
# ARCH is the card's gfx target (gfx1030 for the 6900 XT, gfx1100 for the 7900 XTX, gfx1201 for the R9700). The build needs no card;
# the run needs exactly one, so call it under a per-card lease that hides the others, e.g.
#   agent-lease acquire gpu3 --ttl 30m --purpose "RUM26 S3a W4 small-row A/B" -- tools/lab/radiance/w4_small_rows_ab.sh gfx1030 OUT
# Both forms (GU, DN) at M = 1,2,4,8,9 take about a minute; the table goes to OUT/ARCH.txt and stdout.
set -euo pipefail
ARCH=${1:?arch}; OUT=${2:?out dir}; shift 2
[ "${1:-}" = "--" ] && shift
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
C=$REPO/engines/radiance/components
SRC=${RADIANCE_SRC:?set RADIANCE_SRC to the matched Radiance source tree (abi/, kernelcommon/)}
mkdir -p "$OUT"
BIN=$OUT/w4_small_rows_ab-$ARCH
hipcc -O2 -std=c++17 --offload-arch="$ARCH" -D__HIP_PLATFORM_AMD__ \
  -I"$HERE" -I"$C/moe-remote" -I"$C/libr2d-bc" -I"$SRC/abi" -I"$SRC/kernelcommon" -I"$SRC" \
  "$HERE/w4_small_rows_ab.hip" "$C/libr2d-bc/r2_w4_rows_contract.cpp" -o "$BIN"
"$BIN" "$@" | tee "$OUT/$ARCH.txt"
