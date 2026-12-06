#!/bin/bash
# One card window for RUM32/RUM33 (three checks, one lease). Needs the cards gpu0,gpu1,gpu2 and nothing else on them.
#
#   agent-lease acquire gpu0,gpu1,gpu2 --ttl 30m --est 15m --purpose "RUM33 window" -- \
#       tools/lab/radiance/rum33_window.sh OUT
#   env: HOME_DIR (radiance home with libr3, libr3d, libr4d-bc, libr4d, libref), KBENCH, BUILD (lane build dir),
#        CONT_A, CONT_B (the 2*W/W containers from shape_container.py), R9700_MODEL, MANIFEST (bc-serve manifest),
#        CAPDIR/MODEL for the replay, as w4-replay-hash.sh.
# Steps (each prints one PASS/FAIL line; the exit status is the number of failures):
#   1 tile bench   libr3 vs libr3d, gemm_nt_q at M 65..2048 on both containers, on the first card; kbench_compare.py bands.
#   2 selection    libr4d_bc_selection.py run on the third card (the R9700).
#   3 engine start W4 helper replay on the first card with EXPECT_KERNEL for the registry-selected moe row.
set -u
OUT=${1:?usage: rum33_window.sh OUT}
mkdir -p "$OUT"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
IFS=, read -r CARD0 _ CARD2 <<<"${ROCR_VISIBLE_DEVICES:?run under a three-card lease}"
[ -n "$CARD2" ] || { echo "need three cards in the lease"; exit 64; }
fail=0
step() { local n=$1 name=$2; shift 2; if "$@" >"$OUT/$n.log" 2>&1; then echo "PASS $n $name"; else echo "FAIL $n $name (see $OUT/$n.log)"; fail=$((fail+1)); fi; }

tile() {
  export ROCR_VISIBLE_DEVICES=$CARD0
  for c in "$CONT_A" "$CONT_B"; do
    tag=$(basename "$(dirname "$c")")
    for lib in libr3 libr3d; do
      "$KBENCH" -m "$c" --home "$HOME_DIR" --kernels "$lib:libref" --op gemm_nt_q --max-tok 2048 --bench \
        --report "$OUT/tile-$tag-$lib.md" || return 1
    done
    python3 "$HERE/kbench_compare.py" "$OUT/tile-$tag-libr3.md" "$OUT/tile-$tag-libr3d.md" --op gemm_nt_q \
      --json "$OUT/tile-$tag.json" || return 1
  done
}
selection() {
  ROCR_VISIBLE_DEVICES=$CARD2 python3 "$HERE/libr4d_bc_selection.py" run --home "$HOME_DIR" --kbench "$KBENCH" \
    --model "$R9700_MODEL" --out "$OUT/selection"
}
engine() {
  set -o pipefail
  ROCR_VISIBLE_DEVICES=$CARD0 DEV=$CARD0 EXPECT_KERNEL="${EXPECT_KERNEL:-moe_w4}" TRACEDIR="$OUT/trace" \
    bash "$HERE/w4-replay-hash.sh" "$MANIFEST" | tee "$OUT/replay.txt" | grep replay_hash >/dev/null
}
step 1 "tile bench libr3 vs libr3d" tile
step 2 "R9700 libr4d-bc selection" selection
[ "${SKIP_ENGINE:-0}" = 1 ] || step 3 "registry-rows engine start" engine
echo "failures: $fail"
exit $fail
