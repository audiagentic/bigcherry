#!/usr/bin/env bash
# CPU-only Slice 1 build/run. Output directory is explicit, outside source.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: bash w4-decode-check.sh OUTPUT_DIR [checker arguments]}
shift
mkdir -p "$OUT"
export ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99
nice -n 15 "${CXX:-g++}" -O2 -std=c++20 -Wall -Wextra -Werror \
    "$HERE/w4-decode-check.cpp" -o "$OUT/w4-decode-check"
if (( $# )); then
    nice -n 15 "$OUT/w4-decode-check" "$@"
else
    nice -n 15 "$OUT/w4-decode-check" --selftest
    nice -n 15 "$OUT/w4-decode-check" --fake
fi
