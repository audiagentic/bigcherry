#!/usr/bin/env bash
# RUM26 S3a: build and run w4_small_rows_ab.hip (private W4 small-row GEMV vs the owned OutputLane row kernel) for one card.
#   [STOCK_DIR=<bundle>/radiance_home/kernels] w4_small_rows_ab.sh ARCH OUT_DIR [-- extra w4_small_rows_ab args]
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
# every card of the machine gets a code object: a binary without one for a visible card crashes at the first launch, even when
# that card is not the one used
hipcc -O2 -std=c++17 --offload-arch=gfx1030 --offload-arch=gfx1100 --offload-arch=gfx1201 -D__HIP_PLATFORM_AMD__ \
  -I"$HERE" -I"$C/moe-remote" -I"$C/libr2d-bc" -I"$SRC/abi" -I"$SRC/kernelcommon" -I"$SRC" \
  "$HERE/w4_small_rows_ab.hip" "$C/libr2d-bc/r2_w4_rows_contract.cpp" -ldl -o "$BIN"
STOCK=()
# The stock arm is the row the engine selects for the W4NL64 expert planes on this card, from the bundle's libraries: the library that
# carries ARCH's code object and exports a W4 row over libr4d's stored form, libr3d-bc's moe_gemm_w4a8_bc on gfx1100 and libr4d's
# moe_gemm_w4a8 on gfx1201, libr2d-bc's moe_gemm_w4a8_bc on gfx1030. (libr3d.so's own moe_gemm_w4a8 is a different row: two's-complement int4 planes with bf16
# scales, not this form.) STOCK_DIR is the bundle's kernels folder; STOCK_LIB and STOCK_ROW name one library and row instead.
STOCK_ROW=${STOCK_ROW:-}
if [ -z "${STOCK_LIB:-}" ] && [ -n "${STOCK_DIR:-}" ]; then
  for row in moe_gemm_w4a8_bc moe_gemm_w4a8; do
    for f in "$STOCK_DIR"/*.so; do
      if grep -qa "amdhsa--$ARCH" "$f" && grep -qaP "\\x00$row\\x00" "$f"; then STOCK_LIB=$f; STOCK_ROW=$row; break 2; fi
    done
  done
  [ -n "${STOCK_LIB:-}" ] && echo "stock arm: $STOCK_ROW in $STOCK_LIB" || echo "no library in $STOCK_DIR has a $ARCH W4 row: no stock arm"
fi
[ -n "${STOCK_LIB:-}" ] && STOCK=(--stock-lib "$STOCK_LIB")
[ -n "$STOCK_ROW" ] && STOCK+=(--stock-row "$STOCK_ROW")
"$BIN"
STOCK=()
# The stock arm is the moe_gemm_w4a8 row of the bundle's library that carries ARCH's code object and exports that row (libr3d.so on
# gfx1100, libr4d.so on gfx1201, none on gfx1030). STOCK_DIR is the bundle's kernels folder; STOCK_LIB names one library instead.
if [ -z "${STOCK_LIB:-}" ] && [ -n "${STOCK_DIR:-}" ]; then
  for f in "$STOCK_DIR"/*.so; do
    if grep -qa "amdhsa--$ARCH" "$f" && grep -qaP '\x00moe_gemm_w4a8\x00' "$f"; then STOCK_LIB=$f; break; fi
  done
  [ -n "${STOCK_LIB:-}" ] && echo "stock arm library: $STOCK_LIB" || echo "no library in $STOCK_DIR has a $ARCH moe_gemm_w4a8 row: no stock arm"
fi
[ -n "${STOCK_LIB:-}" ] && STOCK=(--stock-lib "$STOCK_LIB")
"$BIN" --arch "$ARCH" ${STOCK[@]+"${STOCK[@]}"} "$@" | tee "$OUT/$ARCH.txt"
