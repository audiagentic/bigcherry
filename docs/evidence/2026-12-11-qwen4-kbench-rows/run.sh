#!/bin/bash
B=<work-root>/builds/<build>/bin/rad-kbench
H=<work-root>/installed-radiance/releases/bc-radiance-2090.3.0/radiance_home
M=<models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq8r-df2.rad
export RADIANCE_HOME=$H
OPS="--op gemm_nt_q --op moe_gemm_q --op hc_ --op logits_gemm --op ar_gather"
cd <scratch>
$B -m $M --home $H --kernels libbciqr:libr3d-bc:libgeneric:libgeneric_gfx11:libr2_generic:libr3moe:libref $OPS --max-cases 1 --timing-only --bench-warm-ms 1500 --report ours.md > ours.log 2>&1
$B -m $M --home $H --kernels libbciqr:libr3d:libgeneric_gfx11:libr3moe:libref $OPS --max-cases 1 --timing-only --bench-warm-ms 1500 --report stock.md > stock.log 2>&1
$B -m $M --home $H --kernels libbciqr:libr3d-bc:libgeneric:libgeneric_gfx11:libr2_generic:libr3moe:libref $OPS --max-cases 1 --timing-only --bench-warm-ms 1500 --report ours2.md > ours2.log 2>&1
