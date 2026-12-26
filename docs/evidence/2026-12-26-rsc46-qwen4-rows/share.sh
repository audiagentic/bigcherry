#!/usr/bin/env bash
# NSEQ=2048 one-query sequences sharing all but their last page. Under a one-card XTX lease.
set -uo pipefail
B=<test-home>; k=$B/radiance_home/kernels
export HIP_VISIBLE_DEVICES=0 ROCM_PATH=/opt/rocm-7.2.4 LD_LIBRARY_PATH=/opt/ffmpeg6/lib:/opt/rocm-7.2.4/lib:$B/radiance_home/lib
cd "$(dirname "$0")"
export CASES=1:512,1:2048 NSEQ=2048 SHARE=1
for op in decode decode_ghq prefill; do
  for so in "libr3d attn_${op}_h256_gqa8_bs4_i8" "libr3d-bc attn_${op}_h256_gqa8_bs4_i8_bc" "libr3d-exp attn_${op}_h256_gqa8_b16i8_bc"; do
    [ $op = decode ] && [ "${so% *}" = libr3d-bc ] && continue
    for speed in 0 1; do
      if [ $speed = 1 ]; then SPEED=1 REPS=11 timeout 300 ./packed_share $k/${so% *}.so ${so#* } 0 || echo "FAIL $so rc=$?"
      else timeout 300 ./packed_share $k/${so% *}.so ${so#* } 0 || echo "FAIL $so rc=$?"; fi
    done
  done
done
echo SHARE-DONE
