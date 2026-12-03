#!/usr/bin/env bash
# H08 lane quant + reduce chain oracle: CPU-only build/run (H08 of the light harness ladder).
# The oracle and its test are header-only C++17 with standard headers only; no card, worker or server.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${1:?usage: bash h08-lane-oracle.sh OUTPUT_DIR}
mkdir -p "$OUT"
export ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99
nice -n 15 "${CXX:-g++}" -O2 -ffp-contract=off -std=c++17 -Wall -Wextra -Werror \
    "$HERE/h08_lane_oracle_test.cpp" -o "$OUT/h08_lane_oracle_test"
nice -n 15 "$OUT/h08_lane_oracle_test"
