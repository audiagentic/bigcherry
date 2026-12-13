#!/bin/bash
# RUM32 D3-2: own libr3d-bc rows against the stock native library, correctness against libref and device time, on one gfx1100 card.
set -u
O=<scratch>
B=<work-root>/builds/<build>/bin/rad-kbench
H=$O/home
U=$(rocminfo | awk '/^  Name: +gfx/ {n=$2} /^  Uuid: +GPU-/ {if (n=="gfx1100") {print $2; exit}}')
export ROCR_VISIBLE_DEVICES=$U RADIANCE_HOME=$H
OURS=libbciqr:libr3d-bc:libr3d:libgeneric_gfx11:libr3moe:libref
STOCK=libbciqr:libr3d:libgeneric_gfx11:libr3moe:libref
declare -A MODEL=(
 [qwen4]=<models-root>/qwen4-35B-A3B/rad/qwen4-35b-a3b-iq8r-df2.rad
 [q27]=<models-root>/qwen3.8-27b-iq8r-dflash/qwen3.8-27b-iq8r-dflash.rad
 [flash]=<models-root>/qwen3.8-next-flash-fp8-iq4r-moe/qwen3.8-next-flash-fp8-iq4r-moe.rad)
for k in qwen4 q27 flash; do
  for arm in ours stock; do
    if [ $arm = ours ]; then K=$OURS; else K=$STOCK; fi
    timeout 1500 $B -m "${MODEL[$k]}" --home $H --cache-dir $O/cache2-$k-$arm --kernels $K --op all_gather --op all_reduce --op ar_gather_hc_write --op ar_hc_write --op ar_rmsnorm_had_quant_i8g --op attn_dense --op attn_paged --op attn_paged_gate_had_quant --op gate_had_quant_i8g --op gated_had_quant_i8g --op gated_quant_fp8 --op gdn_chunk_scan --op gdn_conv_recurrent_update --op gdn_conv_recurrent_update_had --op gdn_kkt_solve --op gdn_recurrent_update --op gemm_nt --op gemm_nt_bias --op gemm_nt_q --op had_quant_act_i8g --op hc_enter --op hc_read --op hc_write --op hc_write_read --op logits_gemm --op moe_gather --op moe_gemm --op moe_gemm_q --op moe_scatter --op mtp_enter --op prefetch --op qsa_score --op quant_act_fp8 --op quant_act_i8g --op rmsnorm_had_quant_i8g --op router_gemm_topk_scatter --max-cases 1 --bench --bench-warm-ms 300 --report $O/b-$k-$arm.md > $O/b-$k-$arm.log 2>&1
    echo "$(date -u +%T) $k $arm exit $?" >> $O/progress2.txt
  done
done
echo done >> $O/progress2.txt
