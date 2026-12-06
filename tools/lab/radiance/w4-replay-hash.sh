#!/bin/bash
# Cross-build identity check for the remote-MoE worker on W4 (Flash-Next): replay real captured requests in ONE worker process and
# print a hash of the helper's result bytes for each (RCS05). Run it on a baseline build and on a candidate build with the same
# captures and settings; every replay_hash line must match. (rel_l2 only bounds the error; this proves bit identity.)
# Usage: BUILD=<lane build dir> [CAPDIR=<dir>] [N=4] [DEV=0 (card index)] [ROLE=helper0]
#   [EXPECT_KERNEL=<regex>] [FORBID_KERNEL=<regex>] [TRACEDIR=<dir>]: run under rocprofv3 --kernel-trace and fail (issued_rows.py) when
#   no launched kernel matches EXPECT_KERNEL or one matches FORBID_KERNEL (equal hashes do not show that a new row ran).
# tools/lab/radiance/w4-replay-hash.sh MANIFEST   (set MODEL for another container;
# MANIFEST is the per-run bc-serve manifest the helper reads its configuration from)
set -u
B=${BUILD:?set BUILD to the lane build directory}
MANIFEST=${1:?usage: w4-replay-hash.sh MANIFEST (the per-run bc-serve manifest)}
W=${WORK:-${BC_WORK_ROOT}}
M=${MODEL:-${BC_MODEL_ROOT}/radiance/StillDeadcode/qwen3.8-next-flash-fp8-iq4r-moe/qwen3.8-next-flash-fp8-iq4r-moe.rad}
FILES=$(ls -S ${CAPDIR:-$W/captures}/*.bin | head -${N:-4} | tr '\n' ' ')
source "$(dirname "${BASH_SOURCE[0]}")/lab-env.sh"
TRACE=()
if [ -n "${EXPECT_KERNEL:-}${FORBID_KERNEL:-}" ]; then
  TRACEDIR=${TRACEDIR:-$(mktemp -d "${W}/w4-replay-trace.XXXXXX")}
  TRACE=(rocprofv3 --kernel-trace --output-format csv -d "$TRACEDIR" -o replay --)
fi
env HIP_VISIBLE_DEVICES=0 ROCR_VISIBLE_DEVICES="${DEV:-0}" \
  timeout 3600 "${TRACE[@]}" "$B/radiance_home/bin/bc-serve" helper-exec "$MANIFEST" "${ROLE:-helper0}" -- "$B/radiance_home/helpers/r3_moe_worker" \
  --replay-sweep "$M" $FILES 2>&1 | \
  grep -E "^SWEEP|^replay_hash|^r3_moe_worker: [a-z_0-9]+ -> "
rc=${PIPESTATUS[0]}
[ "$rc" -eq 0 ] || exit "$rc"
if [ ${#TRACE[@]} -gt 0 ]; then
  args=()
  [ -n "${EXPECT_KERNEL:-}" ] && args+=(--expect "$EXPECT_KERNEL")
  [ -n "${FORBID_KERNEL:-}" ] && args+=(--forbid "$FORBID_KERNEL")
  python3 "$(dirname "${BASH_SOURCE[0]}")/issued_rows.py" "$(find "$TRACEDIR" -name "*kernel_trace.csv" | head -1)" "${args[@]}"
fi
