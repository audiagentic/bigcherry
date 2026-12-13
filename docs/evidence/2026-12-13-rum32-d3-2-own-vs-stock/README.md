# RUM32 D3-2: libr3d-bc rows against the stock libr3d, equality and device time (2026-12-13)

`rad-kbench` on one gfx1100 card (7900 XTX), stock power, bc-radiance 2090.7.1 libraries, three containers: Qwen4 IQ8R, the 27B IQ8R DFlash and the Flash-Next fp8 IQ4R-MoE.
`run.sh` is the command: every op of the 65 redundant rows, `--max-cases 1 --bench`, kernel lists `libbciqr:libr3d-bc:libr3d:libgeneric_gfx11:libr3moe:libref` (ours) and
`libbciqr:libr3d:libgeneric_gfx11:libr3moe:libref` (stock). Each case is compared with libref; `pairs.py` pairs the same (op, geometry) in both runs.

`rows.csv`: per own row, the cases run, the cases with no stock case (stock declines that geometry), cases whose verdict was not ok on either side, the worst rel_l2 against
libref for each side, and stock time over own time (below 1: stock is faster). 33 of the 65 rows were reached by these containers; the other 32 are untouched here.

Decision rule: a row is deleted only when every case is ok on both sides, stock has a case for every geometry ours ran, and stock is not slower than ours at any case beyond the
3% run-to-run spread recorded in D3-1. Otherwise it stays.

Result: 15 rows delete (stock equal or faster at every case): attn_vit_h72_bf16_bc, gdn_chunk_scan_k128_v128_c64_bf16_bc, gdn_kkt_solve_k128_c64_bf16_bc, gemm_bf16_nt_bias_tiled_bc,
gemm_bf16_nt_m64_bc, gemm_bf16_nt_tiled_bc, had_quant_act_iq8r_bc, hc_enter_bf16_bc, hc_write_bf16_bc, hc_write_read_e4m3_bc, logits_gemm_i8_bc, moe_gather_bf16_bc,
moe_scatter_i32_bc, mtp_enter_e4m3_bc, qsa_score_bf16_bc. Several are large wins (gdn_chunk_scan 5x, qsa_score 3.7x, attn_vit 2.2x, hc_write_read 3x faster on stock).
18 rows stay: stock is slower at some geometry (gated_quant_fp8, gdn_recurrent_update, gemm_bf16_nt_m16, gemm_i8a8_nt_m16, gemm_iq8r_nt_m16, had_quant_act_i8g, hc_read_e4m3,
hc_read_e4m3_general, moe_gemm_w4a8i8, quant_act_i8g, gemm_nt_q_iq8r_halo_tiled up to 1.05) or has no case for some geometry (attn_decode_*, gemm_i8a8_tiled, moe_gemm_bf16,
moe_gemm_i8a8, router_gemm_topk_scatter, attn_prefill_h256_gqa6_bf16kv).

Limits: one case per distinct geometry, kernel timing only, one card; the engine's selection of the stock row at each band is the D3-0 coverage matrix, not re-derived here.
