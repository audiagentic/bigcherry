#!/bin/bash
# RUM22 S1: does libr3's IQ2_XXS expert row (moe_gemm_ggml) and scored-router row (router_scored_topk) give the right answer on a
# gfx1100 card? Runs ggml-row-check.cpp (see its header for what is judged and how: bounds derived per element, exact promises
# stated by the kernels) against a lane build's libr3.so on ONE 7900 XTX under a short per-card lease. No model, no engine.
#
# Usage: B=<radiance lane build dir with the ggml rows in libr3.so> bash tools/lab/radiance/ggml-row-check.sh
#   Env: TTL (lease, default 45m; one unit), CARD (gpu index to lease; default the first gfx1100 of the host inventory),
#        GATE_UP_N GATE_UP_K DOWN_N DOWN_K NE TOPK ROUTE_SCALE (the expert geometry and router scale; default the
#        DeepSeek-V4.1-Flash text values of the RUM22 S1 scope: 4608 5120 5120 2304 384 6 1.5), TOKENS_A/TOKENS_B (default 1,2,16,17,48,49 / 129,2048), SMOKE_N/SMOKE_K (default 200/512),
#        ROUTER_ROWS_A/ROUTER_ROWS_B (default 1,4,5 / 2048), OUT (default $BC_WORK_ROOT/runs/rum22-ggml-row-check/<stamp>).
# Order: rows present, selftest (card-free), then on the card stage A (the cheap decode-band cases) and, only if it passed, stage B, each in two
# processes. Card-free stages first (rows present in the plugin, the checker's own selftest; CHECK_ONLY_FREE=1 stops after them), then the card stage twice
# (two processes) and a comparison of the two runs' output hashes. Exit 0 only if every stage passed.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
TTL=${TTL:-45m}

cd "$REPO" || exit 1
source tools/env/bigcherry-env.sh >/dev/null
B=${B:?set B to a radiance lane build directory}
# B is a lane build dir, or a libr3-only build made from a component snapshot (libr3 under $B/components/libr3; its CMakeCache names the ABI prefix,
# the ROCm SDK and the radiance source it was configured with).
C=$B/components/libr3
LIB=$B/radiance_home/kernels/libr3.so
[ -f "$LIB" ] || LIB=$C/radiance_home/kernels/libr3.so
CACHE=$B/CMakeCache.txt; [ -f "$CACHE" ] || CACHE=$C/CMakeCache.txt
PREFIX=$B/runtime-prefix
[ -d "$PREFIX/include/radiance" ] || PREFIX=$(sed -n 's#^CMAKE_PREFIX_PATH:[A-Z]*=\(.*\)$#\1#p' "$C/CMakeCache.txt" | head -1)
INC=$PREFIX/include/radiance
# The ROCm SDK the build was configured with (its recorded HIP compiler), never the unversioned system one.
ROCM=$(sed -n 's#^CMAKE_HIP_COMPILER:[A-Z]*=\(.*\)/lib/llvm/bin/clang++$#\1#p' "$CACHE" | head -1)
[ -d "$ROCM/include/hip" ] || { echo "no recorded ROCm SDK in $CACHE" >&2; exit 1; }
[ -f "$LIB" ] && [ -f "$INC/rad_abi.h" ] || { echo "no libr3.so / ABI headers for $B" >&2; exit 1; }
# The decode band of the pinned source (sorted rows a launch served by the decode kernels): read from the source the build used.
SRC=$(sed -n 's#^RADIANCE_SRC:[A-Z]*=\(.*\)$#\1#p' "$C/CMakeCache.txt" 2>/dev/null)
[ -n "$SRC" ] || SRC=$(sed -n 's#^CMAKE_HOME_DIRECTORY:[A-Z]*=\(.*\)$#\1#p' "$B/CMakeCache.txt")
BAND=$(sed -n 's#^constexpr int kMdMaxT *= *\([0-9][0-9]*\);.*#\1#p' "$SRC/libr4d/r4d_ds41_ggml.hip" 2>/dev/null | head -1)
[ -n "$BAND" ] || { echo "cannot read kMdMaxT from $SRC/libr4d/r4d_ds41_ggml.hip" >&2; exit 1; }

OUT=${OUT:-$BC_WORK_ROOT/runs/rum22-ggml-row-check/$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"
{ git -C "$REPO" log -1 --format='checkout %H %s'; echo "build $B"; echo "plugin $(sha256sum "$LIB" | cut -c1-16) $LIB"; echo "source $SRC kMdMaxT=$BAND"; } >> "$OUT/summary.txt"

# The checker is built against the ABI headers of the build it loads (it refuses a plugin of another ABI version): one build per
# header digest, card-free, reused across runs.
digest=$(cat "$INC"/rad_abi.h "$INC"/rad_types.h "$HERE/ggml-row-check.cpp" | sha256sum | cut -c1-12)
BIN=${BUILD_DIR:-$BC_WORK_ROOT/builds-rum22/ggml-row-check}/$digest
if [ ! -x "$BIN/ggml-row-check" ]; then
  mkdir -p "$BIN"
  CXX=${CXX:-$(command -v g++-14 || command -v g++)}
  "$CXX" -O2 -std=c++20 -D__HIP_PLATFORM_AMD__ -I"$INC" -I"$ROCM/include" "$HERE/ggml-row-check.cpp" \
    -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lamdhip64 -ldl -lpthread -o "$BIN/ggml-row-check" > "$OUT/build.log" 2>&1 \
    || { tail -20 "$OUT/build.log"; echo "ggml-row-check build failed" >&2; exit 1; }
fi
CHK=$BIN/ggml-row-check

GU_N=${GATE_UP_N:-4608}; GU_K=${GATE_UP_K:-5120}; DN_N=${DOWN_N:-5120}; DN_K=${DOWN_K:-2304}
NE=${NE:-384}; TOPK=${TOPK:-6}; SCALE=${ROUTE_SCALE:-1.5}
SM_N=${SMOKE_N:-200}; SM_K=${SMOKE_K:-512}   # a small ragged-N shape (N not a multiple of 128): reference bound only, no exactness promises
NE=${NE:-384}; TOPK=${TOPK:-6}; SCALE=${ROUTE_SCALE:-1.5}
# Cheapest decode-band cases first (stage A: 1..49 tokens, straddling the band edge kMdMaxT = 288 sorted rows at top-6: 48 tokens = 288 rows in,
# 49 = 294 out), small router rows, then the larger passes (stage B).
TOK_A=${TOKENS_A:-1,2,16,17,48,49}; TOK_B=${TOKENS_B:-129,2048}; RR_A=${ROUTER_ROWS_A:-1,4,5}; RR_B=${ROUTER_ROWS_B:-2048}
common=(--lib "$LIB" --moe-shapes "gate_up:$GU_N:$GU_K:token,down:$DN_N:$DN_K:sorted,smoke:$SM_N:$SM_K:token:ref" --n-expert "$NE" --top-k "$TOPK"
        --decode-band-rows "$BAND" --router-n-expert "$NE" --router-top-k "$TOPK" --route-scale "$SCALE")
ARGS_A=("${common[@]}" --tokens "$TOK_A" --router-rows "$RR_A")
ARGS_B=("${common[@]}" --tokens "$TOK_B" --router-rows "$RR_B")
echo "geometry gate_up ${GU_N}x${GU_K} down ${DN_N}x${DN_K} ne=$NE top_k=$TOPK route_scale=$SCALE stageA tokens=$TOK_A router=$RR_A stageB tokens=$TOK_B router=$RR_B" >> "$OUT/summary.txt"

# Without a card (devices masked per command, so a lease's own card mask is never touched): rows present, the checker's own checks.
if [ -z "${GGML_ROW_CHECK_IN_LEASE:-}" ]; then
  NOCARD=(env ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99)
  echo "== rows present in the plugin" | tee -a "$OUT/summary.txt"
  "${NOCARD[@]}" "$CHK" --lib "$LIB" --rows-only | tee "$OUT/rows.txt" | tee -a "$OUT/summary.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "RESULT FAIL: a required row is missing (rows.txt)" | tee -a "$OUT/summary.txt"; exit 3; }
  echo "== checker selftest" | tee -a "$OUT/summary.txt"
  "${NOCARD[@]}" "$CHK" --selftest > "$OUT/selftest.txt" 2>&1; rc=$?
  tail -3 "$OUT/selftest.txt" | tee -a "$OUT/summary.txt"; [ $rc = 0 ] || { echo "RESULT FAIL: selftest" | tee -a "$OUT/summary.txt"; exit 4; }
  [ -n "${CHECK_ONLY_FREE:-}" ] && { echo "card-free stages passed" | tee -a "$OUT/summary.txt"; exit 0; }
fi

# The card stage: one lease, one XTX, two processes.
if [ -z "${GGML_ROW_CHECK_IN_LEASE:-}" ]; then
  CARD=${CARD:-$(PYTHONPATH=tools python3 -c '
from bigcherry.core import environment as e
d = e.load_default().host(None).devices_for_arch("gfx1100")
print(d[0].index if d else "")')}
  [ -n "$CARD" ] || { echo "no gfx1100 card in the host inventory" >&2; exit 1; }
  exec agent-lease acquire "gpu$CARD" --ttl "$TTL" --est 25m --purpose "RUM22 S1 ggml-row-check: libr3 iq2_xxs moe + scored router on one XTX" --wait \
    -- env GGML_ROW_CHECK_IN_LEASE=1 OUT="$OUT" B="$B" BUILD_DIR="${BUILD_DIR:-}" bash "$HERE/$(basename "${BASH_SOURCE[0]}")"
fi
echo "== card stage (lease held; the command sees only its card)" | tee -a "$OUT/summary.txt"
rocm-smi --showpids 2>&1 | tail -5 >> "$OUT/summary.txt"
# The whole card stage must end inside the lease: a deadline from the TTL (one unit: 90m, 2h), less a margin for the release.
case "$TTL" in *h) TTL_S=$(( ${TTL%h} * 3600 )) ;; *m) TTL_S=$(( ${TTL%m} * 60 )) ;; *s) TTL_S=${TTL%s} ;; *) echo "TTL must be one unit like 45m" >&2; exit 1 ;; esac
T0=$(date +%s); MARGIN=180
runstage() {   # runstage NAME PROCESS ARGS... : one checker run, bounded by what is left of the lease; stops the script on a failure
  local name=$1 proc=$2; shift 2
  local left=$(( TTL_S - MARGIN - ( $(date +%s) - T0 ) ))
  if [ "$left" -lt 60 ]; then echo "RESULT FAIL: lease budget exhausted before stage $name process $proc ($(( $(date +%s) - T0 ))s of ${TTL_S}s used); nothing was left half-run" | tee -a "$OUT/summary.txt"; exit 1; fi
  timeout "$left" "$CHK" "$@" --hash-out "$OUT/hash$name-$proc.txt" > "$OUT/run$name-$proc.txt" 2>&1; local rc=$?
  echo "stage $name process $proc rc=$rc: $(grep -E '^(SUMMARY|RESULT)' "$OUT/run$name-$proc.txt" | tr '\n' ' ')" | tee -a "$OUT/summary.txt"
  [ $rc = 0 ] || { echo "RESULT FAIL: stage $name process $proc (run$name-$proc.txt); later stages not run" | tee -a "$OUT/summary.txt"; exit 1; }
}
runstage A 1 "${ARGS_A[@]}"     # cheapest first: a failure here stops before the long passes
runstage B 1 "${ARGS_B[@]}"
runstage A 2 "${ARGS_A[@]}"     # a second process of each stage: identical output hashes
runstage B 2 "${ARGS_B[@]}"
for st in A B; do
  if cmp -s "$OUT/hash$st-1.txt" "$OUT/hash$st-2.txt"; then echo "stage $st: two processes, identical output hashes ($(wc -l < "$OUT/hash$st-1.txt") cases)" | tee -a "$OUT/summary.txt"
  else echo "RESULT FAIL: stage $st output hashes differ between processes (diff hash$st-1.txt hash$st-2.txt)" | tee -a "$OUT/summary.txt"; exit 1; fi
done
echo "RESULT PASS (read runA-1.txt and runB-1.txt for the |y-ref|/bound ratios; every ratio must stay <= 1)" | tee -a "$OUT/summary.txt"
