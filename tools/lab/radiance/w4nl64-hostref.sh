#!/usr/bin/env bash
# CPU-only RUM19 H05 build/run: the W4NL64 scalar host reference and layout adapter.
# Output directory is explicit, outside source.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: bash w4nl64-hostref.sh OUTPUT_DIR [hostref arguments]}
shift
mkdir -p "$OUT"
export ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99
nice -n 15 "${CXX:-g++}" -O2 -std=c++20 -Wall -Wextra -Werror \
    "$HERE/w4nl64-hostref.cpp" -o "$OUT/w4nl64-hostref"
if (( $# )); then
    nice -n 15 "$OUT/w4nl64-hostref" "$@"
else
    nice -n 15 "$OUT/w4nl64-hostref" --selftest
    nice -n 15 "$OUT/w4nl64-hostref" --pipeline
fi
