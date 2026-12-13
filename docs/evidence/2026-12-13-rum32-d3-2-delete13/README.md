# RUM32 D3-2: thirteen redundant libr3d-bc rows deleted (card-free, 2026-12-13)

Rows deleted: attn_vit_h72_bf16_bc, gdn_chunk_scan_k128_v128_c64_bf16_bc, gdn_kkt_solve_k128_c64_bf16_bc, gemm_bf16_nt_bias_tiled_bc, gemm_bf16_nt_m64_bc, gemm_bf16_nt_tiled_bc,
had_quant_act_iq8r_bc, hc_enter_bf16_bc, hc_write_bf16_bc, hc_write_read_e4m3_bc, moe_scatter_i32_bc, mtp_enter_e4m3_bc, qsa_score_bf16_bc. Basis: docs/evidence/2026-12-13-rum32-d3-2-own-vs-stock
(every case equal, stock covers every geometry, stock never slower beyond 3 percent). logits_gemm_i8_bc and moe_gather_bf16_bc stay for later slices.

`matrix.json` is `tools/lab/radiance/d3_coverage.py <libr3d-bc.so> <libr3d.so>` on the libr3d-bc built from this branch and the shipped pristine libr3d, against
`tools/tests/release/fixtures/shipped_graph_selections.json` and the helper selections. The table now has 105 rows: 16 needed (a band only the -bc row covers),
47 redundant candidates (stock libr3d covers every band the row covers), 40 unreached (no shipped band, no helper selection), 2 helper-only.

Units: r4d_gdn_kkt_solve, r4d_gemm_bf16_nt_tiled, r4d_qsa_score_bf16 and r4d_attn_vit_h72_bf16 are no longer built (listed in gfx11-not-built.toml). The chunk-scan unit stays (it defines
r4d_gdn_dims, which the recurrent-update launchers call) and so does the m64 GEMM unit (the m16 launcher calls it); only their rows go.
