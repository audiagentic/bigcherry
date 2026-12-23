# GLM11 M0: libr3d-bc rows against the rows that take over, one 7900 XTX

Every row a shipped XTX layout selects (M0 case list), timed and checked against stored exact answers, two passes, beside the row that serves the
same operation without libr3d-bc. `ratio` is the other row's time over ours: above 1 ours is faster. Every point is in `points.tsv`. Time and
accuracy are unit-harness measurements, not served speed.

Limits:

- Run on a build from before the int8 head-128 change (#3523): the lines for `attn_prefill_h128_gqa16_i8_bc`, `attn_decode_h128_gqa16_i8_bc` and
  `attn_decode_h128_gqa8_i8_bc` measure the kernels it replaced, and are not used in shadows.toml.
- Faster is not the whole verdict: on the hyper-connection reads and the head-128 gqa-8 window paths the other row's worst error is lower than ours.
- Not covered: all-reduce, the gdn convolution and recurrent rows, the grouped-head-quant decode, the int8 multi row, prefetch, gemm_w2a8.
- The `gate_had_quant` cases of the timed fused group failed with "dtype this kernel does not serve" and have no result.

| our row | takes over | points | ratio min / median / max | steps where ours is faster | worst error ours / other | failed checks (other) |
|---|---|---|---|---|---|---|
| attn_decode_h128_gqa16_i8_bc | libr3d:attn_decode_h128_gqa16_i8 | 12 | 0.63 / 0.91 / 1.10 | 8 | 2.7e-03 / 2.7e-03 | 0 |
| attn_decode_h128_gqa16_i8_bc | libr3d:attn_prefill_h128_gqa16_i8 | 12 | 0.68 / 0.95 / 1.25 | 9, 10, 11, 16 | 3.0e-03 / 2.8e-03 | 0 |
| attn_decode_h128_gqa4_bf16kv_bc | libr3d:attn_decode_h128_gqa4_bf16kv | 9 | 0.70 / 0.76 / 0.86 | - | 2.2e-03 / 2.3e-03 | 0 |
| attn_decode_h128_gqa4_fp8kv_bc | libr3d:attn_paged_fp8_decode | 21 | 2.16 / 16.45 / 131.52 | 1, 2, 4, 8 | 2.3e-03 / 1.4e-04 | 0 |
| attn_decode_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 12 | 2.05 / 2.92 / 5.53 | 1, 2, 4, 8 | 3.1e-03 / 8.2e-04 | 0 |
| attn_decode_h128_gqa8w_i8_bc | libr3d:attn_decode_h128_gqa8w_i8 | 21 | 0.81 / 0.87 / 0.94 | - | 2.8e-03 / 2.8e-03 | 0 |
| attn_decode_h256_gqa6_bf16kv_bc | libr3d:attn_decode_h256_gqa6_bf16kv | 18 | 0.28 / 0.46 / 0.66 | - | 2.3e-03 / 2.3e-03 | 0 |
| attn_decode_h256_gqa8_bs4_i8_bc | libr3d:attn_decode_h256_gqa8_bs4_i8 | 12 | 0.47 / 0.63 / 0.72 | - | 2.9e-03 / 3.1e-03 | 0 |
| attn_prefill_h128_gqa16_i8_bc | libr3d:attn_prefill_h128_gqa16_i8 | 25 | 0.41 / 0.79 / 1.20 | 17 | 2.5e-03 / 2.5e-03 | 0 |
| attn_prefill_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 25 | 0.74 / 1.80 / 9.87 | 17, 34, 68, 136, 272, 544, 2176, 4096 | 2.5e-03 / 1.3e-03 | 0 |
| attn_prefill_h128_gqa8w_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 25 | 0.08 / 0.57 / 1.10 | 17, 34, 2176 | 2.3e-03 / 1.2e-03 | 0 |
| attn_prefill_h256_gqa6_bf16kv_bc | libr3d:attn_prefill_h256_gqa6_bf16kv | 31 | 0.49 / 0.96 / 1.89 | 34, 68, 136, 272, 544, 1088 | 2.1e-03 / 2.1e-03 | 0 |
| attn_prefill_h256_gqa8_bs4_i8_bc | libr3d:attn_prefill_h256_gqa8_bs4_i8 | 37 | 0.32 / 0.54 / 1.34 | 34, 272, 544 | 2.3e-03 / 2.4e-03 | 0 |
| attn_qrow_h128_gqa8_i8_bc | libr3d:attn_window_h128_gqa8_i8kv | 24 | 2.33 / 2.90 / 4.69 | 9, 10, 11, 16 | 2.7e-03 / 2.0e-04 | 0 |
| attn_window_h128_gqa16_i8kv_bc | libr3d:attn_window_h128_gqa16_i8kv | 49 | 0.81 / 0.99 / 1.09 | 1, 2, 4, 9, 17, 34 | 6.9e-04 / 9.9e-04 | 0 |
| bc_gemm_iqr_nt_m64 | libr3d:gemm_nt_q_iqr_m64 | 80 | 0.49 / 0.85 / 1.29 | 2, 4, 16 | 1.9e-04 / 1.3e-04 | 0 |
| bc_gemm_iqr_tiled | libr3d:gemm_nt_q_iqr_tiled | 28 | 0.08 / 0.61 / 1.07 | 4096 | 3.1e-05 / 5.6e-05 | 0 |
| embed_attn_nck_bc | libr3d:embed_attn_h128_bf16 | 12 | 0.52 / 0.62 / 0.68 | - | 3.0e-04 / 3.7e-04 | 0 |
| gated_had_quant_i8g_bc | libr3d:gated_had_quant_i8g_g128_bf16 | 58 | 0.61 / 1.00 / 1.14 | 1, 2, 4, 8, 16, 32, 64, 128, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| gated_had_quant_iq8r_bc | libr3d:gated_had_quant_iq8r | 52 | 0.83 / 1.06 / 1.96 | 32, 64, 128, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| gated_quant_fp8_bc | libr3d:gated_quant_fp8_bf16 | 12 | 1.04 / 1.06 / 2.08 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 | 1.4e-05 / 0.0e+00 | 0 |
| gdp_chunk_nck_bc | libr3d:gdp_chunk_k128_c64_bf16 | 13 | 0.75 / 0.78 / 0.86 | - | 2.6e-04 / 2.3e-04 | 0 |
| gdp_gate_norm_had_quant_i8g_nck_bc | libr3d:gdp_gate_norm_had_quant_i8g | 13 | 1.04 / 1.11 / 1.84 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 1.1e-04 / 7.7e-05 | 0 |
| gdp_update_nck_bc | libr3d:gdp_update_k128_bf16 | 13 | 1.89 / 2.11 / 2.38 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 4.9e-07 / 5.3e-07 | 0 |
| gemm_bf16_nt_m16_bc | libr3d:gemm_nt_bf16_m16_halo | 140 | 0.38 / 0.62 / 1.19 | 16 | 4.0e-04 / 4.0e-04 | 0 |
| gemm_i8a8_nt_m16_bc | libr3d:gemm_nt_q_i8a8_halo_m16 | 173 | 0.44 / 1.17 / 4.26 | 1, 2, 4, 8, 16, 32, 64 | 1.3e-04 / 1.3e-04 | 0 |
| gemm_i8a8_tiled_bc | libr3d:gemm_nt_q_i8a8_halo_tiled | 157 | 0.33 / 0.85 / 1.31 | 130, 260, 520, 1040, 2048, 4096 | 3.6e-05 / 3.6e-05 | 0 |
| gemm_iq8r_nt_m16_bc | libr3d:gemm_nt_q_iq8r_halo_m16 | 175 | 0.61 / 1.04 / 4.53 | 1, 2, 4, 8, 16, 32, 64 | 3.7e-03 / 3.7e-03 | 0 |
| gemm_nt_q_iq8r_halo_tiled_bc | libr3d:gemm_nt_q_iq8r_halo_tiled | 175 | 0.96 / 1.00 / 1.06 | 260, 520, 4096 | 3.4e-03 / 3.4e-03 | 0 |
| had_quant_act_i8g_bc | libr3d:had_quant_act_i8g_halo | 72 | 0.29 / 0.81 / 1.47 | 1, 2, 4, 8, 16, 32, 64, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| hc_read_bf16_bc | libgeneric_gfx11:gen_hc_read_bf16 | 39 | 0.78 / 3.18 / 5.13 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 3.6e-02 / 6.3e-03 | 0 |
| hc_read_e4m3_bc | libgeneric_gfx11:gen_hc_read_e4m3 | 13 | 1.06 / 3.12 / 4.48 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 4.1e-02 / 1.2e-02 | 0 |
| hc_read_e4m3_general_bc | libgeneric_gfx11:gen_hc_read_e4m3 | 13 | 0.35 / 2.74 / 4.75 | 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 4.0e-02 / 2.6e-03 | 0 |
| hc_write_read_e4m3_bc | libgeneric_gfx11:gen_hc_write_read_e4m3 | 5 | 0.60 / 0.80 / 1.40 | 8, 16 | 3.0e-02 / 3.3e-03 | 0 |
| kv_store_fp8_bc | none:- | 26 | - | - | 0.0e+00 / 0.0e+00 | 0 |
| logits_gemm_i8_bc | libr3d:logits_gemm_i8 | 45 | 0.42 / 0.89 / 0.99 | - | 1.8e-06 / 1.7e-06 | 0 |
| moe_gather_bf16_bc | libgeneric_gfx11:gen_moe_gather_bf16 | 24 | 0.87 / 1.44 / 2.17 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 | 0.0e+00 / 0.0e+00 | 0 |
| moe_gather_inv_nck_bc | libr3d:moe_gather_inv_bf16 | 13 | 0.78 / 1.07 / 1.41 | 1, 2, 4, 8, 16, 32, 64, 128, 256 | 0.0e+00 / 0.0e+00 | 0 |
| moe_gemm_bf16_bc | libr3d:moe_gemm_bf16 | 48 | 1.38 / 2.92 / 18.82 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 | 4.4e-04 / 2.3e-04 | 0 |
| moe_gemm_i8a8_bc | libr3d:moe_gemm_i8a8 | 24 | 1.31 / 1.63 / 9.16 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 | 0.0e+00 / 0.0e+00 | 0 |
| moe_gemm_mxfp4a8_nck_bc | libr3d:moe_gemm_mxfp4a8 | 26 | 0.20 / 1.00 / 4.02 | 2, 4, 8, 16, 32 | 4.0e-05 / 2.7e-05 | 0 |
| moe_mxfp4_relu2_fp8_nck_bc | none:- | 13 | - | - | 0.0e+00 / 0.0e+00 | 0 |
| moe_scatter_inv_nck_bc | libr3d:moe_scatter_inv_i32 | 13 | 0.93 / 1.00 / 1.20 | 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| qk_norm_rope_gate_kv_store_page16_b16i8_bc | none:- | 14 | - | - | 0.0e+00 / 0.0e+00 | 0 |
| quant_act_fp8_nck_bc | libr3d:quant_act_fp8_g32 | 13 | 0.70 / 0.88 / 2.50 | 256, 512, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| quant_act_i8g_bc | libr3d:quant_act_i8g_bf16 | 13 | 1.24 / 1.24 / 2.30 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| relu2_clamped_had_quant_i8g_nck_bc | libr3d:relu2_clamped_had_quant_i8g | 26 | 0.70 / 1.05 / 2.64 | 1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| relu2_clamped_quant_fp8_nck_bc | libr3d:relu2_clamped_quant_fp8_g32 | 13 | 0.88 / 1.02 / 1.67 | 64, 128, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| rmsnorm_had_quant_iq8r_bc | libr3d:rmsnorm_had_quant_iq8r | 39 | 0.98 / 1.15 / 1.23 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 0.0e+00 / 0.0e+00 | 0 |
| wres_read_had_quant_i8g_dual_nck_bc | none:- | 13 | - | - | 0.0e+00 / 0.0e+00 | 0 |
| wres_read_had_quant_i8g_nck_bc | libr3d:wres_read_had_quant_i8g | 13 | 1.08 / 1.28 / 1.29 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096 | 6.8e-04 / 1.1e-04 | 0 |
| wres_read_nck_bc | libr3d:wres_read_bf16 | 13 | 0.97 / 1.04 / 1.16 | 1, 2, 4, 8, 16, 32, 64, 128, 512, 1024 | 0.0e+00 / 0.0e+00 | 0 |
| wres_write_nck_bc | libr3d:wres_write_bf16 | 13 | 1.00 / 1.26 / 1.32 | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048 | 0.0e+00 / 0.0e+00 | 0 |
