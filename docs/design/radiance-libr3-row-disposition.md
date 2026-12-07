# libr3 row disposition (RCS29)

Generated from `tools/tests/release/fixtures/libr3_row_disposition.json` by
`python -m tools.tests.release.libr3_row_disposition`; `test_libr3_row_disposition` fails when this file is stale, when a
row of the built libr3 is missing from the table, or when the table names a row libr3 does not have.

libr3 registers 605 rows. Every one is exactly one of: moved (73), planned (38),
host-pending (7) or dropped (487).

- **moved**: its twin (the name, or the name with `_bc`) is a libr3d-bc row.
- **planned**: a graphed configuration selects it; the named slice moves it. The three graphs are `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx`.
- **host-pending**: a host collective row a graphed configuration selects; moves with the collectives slice.
- **dropped**: no graph of those configurations selects it. The classification is the family's, not the row's:
  `likely-reuse` (a configuration or model that returns would select it) or `useless` (no served or planned model).

The dropped count is PROVISIONAL until the S13 audit covers every shipped configuration. A dropped row is only dropped for good after the S13 migration audit: every shipped configuration is graphed with libr3d-bc
ahead and libr3 present against libr3 alone, and a configuration that selects a dropped row is a blocker (the row moves).

## Restore point

Before libr3 is removed (S14) an annotated tag `rcs29-libr3-restore` is put on the last commit that contains libr3.
It is created and pushed as a tag at S14, not before. No archive copy is kept in the tree. To bring a dropped row back: check the tag out into a worktree, build its libr3
component (`engines/radiance/components/libr3`), find the row by name in the libr4d unit that registers it, and move it
into libr3d-bc the way the moved rows were moved (class A: the shim and prelude carry it, no source fork; class B only
for a statement rewrite). Add the row to `EXPECTED_ROWS` and to this table as moved in the same change.

## host-pending: collective-reached

host collective row a graphed config selects; moves with the collectives slice. 7 rows.

`ar_gather_2rank_host`, `ar_gather_hc_write_host`, `ar_hc_write_host`, `ar_oneshot_2rank_exact_host`, `ar_oneshot_2rank_wht6_host`, `ar_oneshot_2rank_wht6_lane_host`, `ar_rmsnorm_had_quant_iq8r_host`

## moved: moved

moved into libr3d-bc (its twin is a libr3d-bc row). 73 rows.

## planned: S08e

planned: attention gqa12, vit_h72, quant_act, model_bf16, kv_store, qk_norm_rope rows a graphed config selects. 10 rows.

`attn_decode_gq_h256_gqa12_fp8kv`, `attn_decode_h256_gqa12_fp8kv`, `attn_prefill_h256_gqa12_fp8kv`, `attn_vit_h72_bf16`, `had_quant_act_i8g`, `had_quant_act_iq8r`, `kv_store_fp8`, `kv_store_page16_b16i8`, `qk_norm_rope_gate_kv_store_page16_b16i8`, `quant_act_i8g`

## planned: S09

planned: dense bf16 GEMMs, gdn, qsa_score, prefetch rows a graphed config selects. 12 rows.

`gdn_chunk_scan_k128_v128_c64_bf16`, `gdn_conv_recurrent_update_had_k128_v128_bf16`, `gdn_conv_recurrent_update_k128_v128_bf16`, `gdn_kkt_solve_k128_c64_bf16`, `gdn_recurrent_update_k128_v128_bf16_fp32state`, `gemm_bf16_nt_bias_tiled`, `gemm_bf16_nt_m16`, `gemm_bf16_nt_m64`, `gemm_bf16_nt_tiled`, `gemm_w2a8_nt`, `prefetch`, `qsa_score_bf16`

## planned: S10

planned: fused_quant rows a graphed config selects. 7 rows.

`gate_had_quant_i8g`, `gate_had_quant_iq8r`, `gate_quant_fp8`, `gated_had_quant_i8g`, `gated_had_quant_iq8r`, `gated_quant_fp8`, `rmsnorm_had_quant_iq8r`

## planned: S11

planned: moe rows a graphed config selects. 4 rows.

`moe_gather_bf16`, `moe_gemm_bf16`, `moe_scatter_i32`, `router_gemm_topk_scatter_bf16`

## planned: S12

planned: hc family rows a graphed config selects (decision pending: one TU with the register cap, or two). 5 rows.

`hc_enter_bf16`, `hc_read_bf16`, `hc_write_bf16`, `hc_write_read_e4m3`, `mtp_enter_e4m3`

## dropped: attn-paged-unselected (likely-reuse)

paged attention decode/prefill rows for head dims, GQA factors, KV forms or tree/ahead/sink/anchor/rel variants that no graph of Qwen4, 27B or Flash-Next selects. 242 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`attn_ahead_h256_gqa1_bf16kv`, `attn_ahead_h256_gqa1_i8kv`, `attn_ahead_h256_gqa2_bf16kv`, `attn_ahead_h256_gqa2_i8kv`, `attn_ahead_h256_gqa4_bf16kv`, `attn_ahead_h256_gqa4_i8kv`, `attn_ahead_h256_gqa8_bf16kv`, `attn_ahead_h256_gqa8_i8kv`, `attn_anchor_window_h128_gqa1_bf16kv`, `attn_anchor_window_h128_gqa1_i8kv`, `attn_anchor_window_h128_gqa3_bf16kv`, `attn_anchor_window_h128_gqa3_i8kv`, `attn_anchor_window_h256_gqa1_bf16kv`, `attn_anchor_window_h256_gqa1_i8kv`, `attn_anchor_window_h256_gqa2_bf16kv`, `attn_anchor_window_h256_gqa2_i8kv`, `attn_anchor_window_h256_gqa4_bf16kv`, `attn_anchor_window_h256_gqa4_i8kv`, `attn_anchor_window_h256_gqa8_bf16kv`, `attn_anchor_window_h256_gqa8_i8kv`, `attn_anchor_window_h512_gqa1_bf16kv`, `attn_anchor_window_h512_gqa1_i8kv`, `attn_anchor_window_h512_gqa2_bf16kv`, `attn_anchor_window_h512_gqa2_i8kv`, `attn_anchor_window_h512_gqa4_bf16kv`, `attn_anchor_window_h512_gqa4_i8kv`, `attn_anchor_window_h512_gqa8_bf16kv`, `attn_anchor_window_h512_gqa8_i8kv`, `attn_decode_ghq_h256_gqa12_b16f8`, `attn_decode_ghq_h256_gqa12_b16i8`, `attn_decode_ghq_h256_gqa12_bf16kv`, `attn_decode_ghq_h256_gqa12_fp8kv`, `attn_decode_ghq_h256_gqa12_fp8v4`, `attn_decode_ghq_h256_gqa12_i4r`, `attn_decode_ghq_h256_gqa12_i6r`, `attn_decode_ghq_h256_gqa12_i8`, `attn_decode_ghq_h256_gqa12_k6v4`, `attn_decode_ghq_h256_gqa4_bs4_bf16kv`, `attn_decode_ghq_h256_gqa4_bs4_i4r`, `attn_decode_ghq_h256_gqa4_bs4_i6r`, `attn_decode_ghq_h256_gqa4_bs4_i8`, `attn_decode_ghq_h256_gqa6_bs4_b16f8`, `attn_decode_ghq_h256_gqa6_bs4_b16i8`, `attn_decode_ghq_h256_gqa6_bs4_bf16kv`, `attn_decode_ghq_h256_gqa6_bs4_fp8kv`, `attn_decode_ghq_h256_gqa6_bs4_fp8v4`, `attn_decode_ghq_h256_gqa6_bs4_i4r`, `attn_decode_ghq_h256_gqa6_bs4_i6r`, `attn_decode_ghq_h256_gqa6_bs4_i8`, `attn_decode_ghq_h256_gqa6_bs4_k6v4`, `attn_decode_ghq_h256_gqa8_i8`, `attn_decode_gq_h256_gqa12_b16f8`, `attn_decode_gq_h256_gqa12_b16i8`, `attn_decode_gq_h256_gqa12_bf16kv`, `attn_decode_gq_h256_gqa12_fp8v4`, `attn_decode_gq_h256_gqa12_i4r`, `attn_decode_gq_h256_gqa12_i6r`, `attn_decode_gq_h256_gqa12_i8`, `attn_decode_gq_h256_gqa12_k6v4`, `attn_decode_gq_h256_gqa4_bs4_bf16kv`, `attn_decode_gq_h256_gqa4_bs4_i4r`, `attn_decode_gq_h256_gqa4_bs4_i6r`, `attn_decode_gq_h256_gqa4_bs4_i8`, `attn_decode_gq_h256_gqa6_bs4_b16f8`, `attn_decode_gq_h256_gqa6_bs4_b16i8`, `attn_decode_gq_h256_gqa6_bs4_bf16kv`, `attn_decode_gq_h256_gqa6_bs4_fp8kv`, `attn_decode_gq_h256_gqa6_bs4_fp8v4`, `attn_decode_gq_h256_gqa6_bs4_i4r`, `attn_decode_gq_h256_gqa6_bs4_i6r`, `attn_decode_gq_h256_gqa6_bs4_i8`, `attn_decode_gq_h256_gqa6_bs4_k6v4`, `attn_decode_gq_h256_gqa8_i8`, `attn_decode_h128_gqa16_bf16kv`, `attn_decode_h128_gqa16_i8`, `attn_decode_h128_gqa1_bf16kv`, `attn_decode_h128_gqa1_i8`, `attn_decode_h128_gqa2_bf16kv`, `attn_decode_h128_gqa2_i8`, `attn_decode_h128_gqa7_bf16kv`, `attn_decode_h128_gqa7_i8`, `attn_decode_h128_gqa8_bf16kv`, `attn_decode_h128_gqa8_i8`, `attn_decode_h256_gqa12_b16f8`, `attn_decode_h256_gqa12_b16i8`, `attn_decode_h256_gqa12_bf16kv`, `attn_decode_h256_gqa12_fp8v4`, `attn_decode_h256_gqa12_i4r`, `attn_decode_h256_gqa12_i6r`, `attn_decode_h256_gqa12_i8`, `attn_decode_h256_gqa12_k6v4`, `attn_decode_h256_gqa4_bf16kv`, `attn_decode_h256_gqa4_bs4_bf16kv`, `attn_decode_h256_gqa4_bs4_i4r`, `attn_decode_h256_gqa4_bs4_i6r`, `attn_decode_h256_gqa4_bs4_i8`, `attn_decode_h256_gqa4_i8`, `attn_decode_h256_gqa6_bs4_b16f8`, `attn_decode_h256_gqa6_bs4_b16i8`, `attn_decode_h256_gqa6_bs4_bf16kv`, `attn_decode_h256_gqa6_bs4_fp8kv`, `attn_decode_h256_gqa6_bs4_fp8v4`, `attn_decode_h256_gqa6_bs4_i4r`, `attn_decode_h256_gqa6_bs4_i6r`, `attn_decode_h256_gqa6_bs4_i8`, `attn_decode_h256_gqa6_bs4_k6v4`, `attn_decode_h256_gqa8_bf16kv`, `attn_decode_h256_gqa8_i8`, `attn_prefill_h128_gqa16_bf16kv`, `attn_prefill_h128_gqa16_i8`, `attn_prefill_h128_gqa1_bf16kv`, `attn_prefill_h128_gqa1_i8`, `attn_prefill_h128_gqa2_bf16kv`, `attn_prefill_h128_gqa2_i8`, `attn_prefill_h128_gqa2w_bf16kv`, `attn_prefill_h128_gqa2w_i8`, `attn_prefill_h128_gqa7_bf16kv`, `attn_prefill_h128_gqa7_i8`, `attn_prefill_h128_gqa8_bf16kv`, `attn_prefill_h128_gqa8_i8`, `attn_prefill_h128_gqa8w_bf16kv`, `attn_prefill_h128_gqa8w_i8`, `attn_prefill_h256_gqa12_b16f8`, `attn_prefill_h256_gqa12_b16i8`, `attn_prefill_h256_gqa12_bf16kv`, `attn_prefill_h256_gqa12_fp8v4`, `attn_prefill_h256_gqa12_i4r`, `attn_prefill_h256_gqa12_i6r`, `attn_prefill_h256_gqa12_i8`, `attn_prefill_h256_gqa12_k6v4`, `attn_prefill_h256_gqa1_bf16kv`, `attn_prefill_h256_gqa2_bf16kv`, `attn_prefill_h256_gqa2_i8`, `attn_prefill_h256_gqa4_bf16kv`, `attn_prefill_h256_gqa4_bs4_bf16kv`, `attn_prefill_h256_gqa4_bs4_i4r`, `attn_prefill_h256_gqa4_bs4_i6r`, `attn_prefill_h256_gqa4_bs4_i8`, `attn_prefill_h256_gqa4_i8`, `attn_prefill_h256_gqa6_bs4_b16f8`, `attn_prefill_h256_gqa6_bs4_b16i8`, `attn_prefill_h256_gqa6_bs4_bf16kv`, `attn_prefill_h256_gqa6_bs4_fp8kv`, `attn_prefill_h256_gqa6_bs4_fp8v4`, `attn_prefill_h256_gqa6_bs4_i4r`, `attn_prefill_h256_gqa6_bs4_i6r`, `attn_prefill_h256_gqa6_bs4_i8`, `attn_prefill_h256_gqa6_bs4_k6v4`, `attn_prefill_h256_gqa8_bf16kv`, `attn_prefill_h256_gqa8_i8`, `attn_prefill_h64_gqa4_bf16kv`, `attn_prefill_h64_gqa4_i8`, `attn_qrow_ahead_h256_gqa1_bf16kv`, `attn_qrow_ahead_h256_gqa1_i8kv`, `attn_qrow_ahead_h256_gqa2_bf16kv`, `attn_qrow_ahead_h256_gqa2_i8kv`, `attn_qrow_ahead_h256_gqa4_bf16kv`, `attn_qrow_ahead_h256_gqa4_i8kv`, `attn_qrow_ahead_h256_gqa8_bf16kv`, `attn_qrow_ahead_h256_gqa8_i8kv`, `attn_qrow_h128_gqa16_bf16kv`, `attn_qrow_h128_gqa16_i8kv`, `attn_qrow_h128_gqa1_bf16kv`, `attn_qrow_h128_gqa1_i8kv`, `attn_qrow_h128_gqa4_bf16kv`, `attn_qrow_h128_gqa4_i8kv`, `attn_qrow_h256_gqa1_bf16kv`, `attn_qrow_h256_gqa1_i8kv`, `attn_qrow_h256_gqa2_bf16kv`, `attn_qrow_h256_gqa2_i8kv`, `attn_qrow_h256_gqa4_bf16kv`, `attn_qrow_h256_gqa4_i8kv`, `attn_qrow_h256_gqa8_bf16kv`, `attn_qrow_h256_gqa8_i8kv`, `attn_qrow_h512_gqa16_bf16kv`, `attn_qrow_h512_gqa16_i8kv`, `attn_qrow_h512_gqa1_bf16kv`, `attn_qrow_h512_gqa1_i8kv`, `attn_qrow_h512_gqa2_bf16kv`, `attn_qrow_h512_gqa2_i8kv`, `attn_qrow_h512_gqa4_bf16kv`, `attn_qrow_h512_gqa4_i8kv`, `attn_qrow_h512_gqa8_bf16kv`, `attn_qrow_h512_gqa8_i8kv`, `attn_qrow_tree_h256_gqa1_bf16kv`, `attn_qrow_tree_h256_gqa1_i8kv`, `attn_qrow_tree_h256_gqa2_bf16kv`, `attn_qrow_tree_h256_gqa2_i8kv`, `attn_qrow_tree_h256_gqa4_bf16kv`, `attn_qrow_tree_h256_gqa4_i8kv`, `attn_qrow_tree_h256_gqa8_bf16kv`, `attn_qrow_tree_h256_gqa8_i8kv`, `attn_qrow_tree_h512_gqa1_bf16kv`, `attn_qrow_tree_h512_gqa1_i8kv`, `attn_qrow_tree_h512_gqa2_bf16kv`, `attn_qrow_tree_h512_gqa2_i8kv`, `attn_qrow_tree_h512_gqa4_bf16kv`, `attn_qrow_tree_h512_gqa4_i8kv`, `attn_qrow_tree_h512_gqa8_bf16kv`, `attn_qrow_tree_h512_gqa8_i8kv`, `attn_rel_h128_gqa1_bf16kv`, `attn_rel_h128_gqa1_i8kv`, `attn_rel_h128_gqa2_bf16kv`, `attn_rel_h128_gqa2_i8kv`, `attn_rel_h128_gqa3_bf16kv`, `attn_rel_h128_gqa3_bf16kv_short`, `attn_rel_h128_gqa3_i8kv`, `attn_rel_h128_gqa3_i8kv_short`, `attn_rel_h128_gqa4_bf16kv`, `attn_rel_h128_gqa4_i8kv`, `attn_rel_h128_gqa8_bf16kv`, `attn_rel_h128_gqa8_i8kv`, `attn_window_h128_gqa16_bf16kv`, `attn_window_h128_gqa16_i8kv`, `attn_window_h128_gqa1_bf16kv`, `attn_window_h128_gqa1_i8kv`, `attn_window_h128_gqa4_bf16kv`, `attn_window_h128_gqa4_i8kv`, `attn_window_h256_gqa1_bf16kv`, `attn_window_h256_gqa1_i8kv`, `attn_window_h256_gqa2_bf16kv`, `attn_window_h256_gqa2_i8kv`, `attn_window_h256_gqa4_bf16kv`, `attn_window_h256_gqa4_i8kv`, `attn_window_h256_gqa8_bf16kv`, `attn_window_h256_gqa8_i8kv`, `attn_window_h512_gqa16_bf16kv`, `attn_window_h512_gqa16_i8kv`, `attn_window_h512_gqa1_bf16kv`, `attn_window_h512_gqa1_i8kv`, `attn_window_h512_gqa2_bf16kv`, `attn_window_h512_gqa2_i8kv`, `attn_window_h512_gqa4_bf16kv`, `attn_window_h512_gqa4_i8kv`, `attn_window_h512_gqa8_bf16kv`, `attn_window_h512_gqa8_i8kv`, `attn_window_sink_h128_gqa16_bf16kv`, `attn_window_sink_h128_gqa16_i8kv`, `attn_window_sink_h128_gqa8_bf16kv`, `attn_window_sink_h128_gqa8_i8kv`, `attn_window_sink_h64_gqa8_bf16kv`, `attn_window_sink_h64_gqa8_i8kv`

## dropped: attn-split-variants (likely-reuse)

split-KV partial/merge/combine and prefix-self attention rows; no graphed config selects them. 4 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`attn_combine_h256_f32`, `attn_partial_h256_gqa1_bf16`, `attn_partial_merge_h256_f32`, `attn_prefix_self_h128_bf16`

## dropped: collective-unreached (likely-reuse)

collective rows (all-reduce/gather and the fused norm/quant/hc forms) of wire forms or layouts no graphed config selects. 65 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`ar_gather_2rank`, `ar_gather_3rank`, `ar_gather_3rank_host`, `ar_gather_4rank`, `ar_gather_4rank_host`, `ar_gather_8rank`, `ar_gather_8rank_host`, `ar_gather_hc_write`, `ar_gather_hc_write_4rank`, `ar_gather_hc_write_4rank_host`, `ar_hc_write`, `ar_hc_write_4rank`, `ar_hc_write_4rank_host`, `ar_ln_had_quant_i8`, `ar_ln_had_quant_i8_host`, `ar_mhc_post_3rank`, `ar_mhc_post_3rank_host`, `ar_mhc_post_4rank`, `ar_mhc_post_4rank_host`, `ar_mhc_post_4rank_ti8`, `ar_mhc_post_4rank_ti8_host`, `ar_mhc_post_collapse_rmsnorm_3rank`, `ar_mhc_post_collapse_rmsnorm_3rank_host`, `ar_mhc_post_collapse_rmsnorm_4rank`, `ar_mhc_post_collapse_rmsnorm_4rank_host`, `ar_mhc_post_collapse_rmsnorm_4rank_ti8`, `ar_mhc_post_collapse_rmsnorm_4rank_ti8_host`, `ar_oneshot_2rank_exact`, `ar_oneshot_2rank_exact_lane`, `ar_oneshot_2rank_exact_lane_host`, `ar_oneshot_2rank_wht6`, `ar_oneshot_2rank_wht6_lane`, `ar_oneshot_3rank_exact`, `ar_oneshot_3rank_exact_host`, `ar_oneshot_4rank_exact`, `ar_oneshot_4rank_exact_host`, `ar_oneshot_8rank_exact`, `ar_oneshot_8rank_exact_host`, `ar_rmsnorm_bf16`, `ar_rmsnorm_bf16_host`, `ar_rmsnorm_had_quant_i8g`, `ar_rmsnorm_had_quant_i8g_host`, `ar_rmsnorm_had_quant_iq8r`, `ar_rmsnorm_quant_fp8`, `ar_rmsnorm_quant_fp8_host`, `ar_rmsnorm_quant_i8`, `ar_rmsnorm_quant_i8_4rank`, `ar_rmsnorm_quant_i8_4rank_host`, `ar_rmsnorm_quant_i8_host`, `ar_rmsnorm_quant_i8g`, `ar_rmsnorm_quant_i8g_host`, `ar_twoshot_3rank_exact`, `ar_twoshot_3rank_exact_host`, `ar_twoshot_3rank_ti8`, `ar_twoshot_3rank_ti8_host`, `ar_twoshot_4rank_exact`, `ar_twoshot_4rank_exact_host`, `ar_twoshot_4rank_exact_lane`, `ar_twoshot_4rank_exact_lane_host`, `ar_twoshot_4rank_ti8`, `ar_twoshot_4rank_ti8_host`, `ar_twoshot_4rank_ti8_lane`, `ar_twoshot_4rank_ti8_lane_host`, `ar_twoshot_8rank_exact`, `ar_twoshot_8rank_exact_host`

## dropped: deepseek-rows (likely-reuse)

DeepSeek-4.1 rows (mHC, DSA, HCA, VHA, index, sparse sink, vit/pack); same condition as the MLA rows (RUM22). 27 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`attn_res_mix3_bf16`, `attn_res_mix4_bf16`, `ds41_attn_sparse_sink_d512_bf16`, `ds41_index_candidates`, `ds41_index_score_d128_bf16`, `ds41_index_topk`, `ds41_pack3x3_bf16`, `ds41_rope_rows_bf16`, `ds41_span_rows_bf16`, `ds41_vit_rope2d_bf16`, `dsa_index_store_fp8`, `dsa_score_fp8`, `dsa_token_score_fp8`, `dsa_token_select_i32`, `dspark_walk_step_f32`, `hc_project_bf16`, `hca_attn_bf16`, `hca_compress_bf16`, `mhc_collapse_bf16`, `mhc_collapse_rmsnorm_bf16`, `mhc_mix_bf16`, `mhc_post_collapse_rmsnorm_bf16`, `mtp_enter_bf16`, `stream_gate_add_bf16`, `vha_postmix_bf16`, `vha_postmix_finish_bf16`, `vha_postmix_partial_bf16`

## dropped: gdn-tree-variants (likely-reuse)

gated delta-net tree-speculation variants; no graphed config selects them. 2 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, `gdn_conv_recurrent_update_tree_k128_v128_bf16`

## dropped: kv-rope-variants (likely-reuse)

KV store, qk-norm/rope/gate store and round-trip variants for KV forms or geometries no graphed config selects. 29 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`kv_store_b16f8`, `kv_store_b16i8`, `kv_store_fp8v4`, `kv_store_i4r`, `kv_store_i6r`, `kv_store_k6v4`, `kv_store_page16_b16f8`, `kv_store_page16_fp8v4`, `kv_store_page16_k6v4`, `kv_store_streamed_fp8`, `kv_store_streamed_i4r`, `kv_store_streamed_i6r`, `qk_norm_rope_gate_kv_store_b16f8`, `qk_norm_rope_gate_kv_store_b16i8`, `qk_norm_rope_gate_kv_store_fp8v4`, `qk_norm_rope_gate_kv_store_i4r`, `qk_norm_rope_gate_kv_store_i6r`, `qk_norm_rope_gate_kv_store_k6v4`, `qk_norm_rope_gate_kv_store_page16_b16f8`, `qk_norm_rope_gate_kv_store_page16_fp8v4`, `qk_norm_rope_gate_kv_store_page16_k6v4`, `qk_norm_rope_gate_kv_store_streamed_i4r`, `qk_norm_rope_gate_kv_store_streamed_i6r`, `quant_roundtrip_fp4_bf16`, `quant_roundtrip_fp8_bf16`, `rmsnorm_rope_roundtrip_fp4_bf16`, `rmsnorm_rope_roundtrip_fp8_bf16`, `rope_rows_roundtrip_fp4_bf16`, `rope_rows_roundtrip_fp8_bf16`

## dropped: mla-attention (likely-reuse)

MLA attention rows; DeepSeek attention returns with graph/recon when its config exists (RUM22, S13 list). 15 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`mla_attn_bf16`, `mla_attn_fp8kv`, `mla_attn_matrix_bf16`, `mla_attn_matrix_fp8kv`, `mla_attn_paged_bf16`, `mla_attn_paged_tile_bf16`, `mla_attn_rows_bf16`, `mla_attn_rows_fp8kv`, `mla_attn_sparse_bf16`, `mla_attn_sparse_i8`, `mla_expand_paged_bf16`, `mla_expand_rows_bf16`, `mla_gate_slice_bf16`, `mla_project_bf16`, `mla_q_pack_bf16`

## dropped: model-format-other (useless)

ggml-format GEMM, logits, embed-lookup and LoRA rows of other containers; Qwen logits are the hand row logits_gemm_i8_bc. 25 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`embed_lookup_ggml_qk256`, `embed_lookup_ggml_qk32`, `embed_lookup_planes_bf16`, `gemm_bf16_nt_multi`, `gemm_bf16x12_nt_m16`, `gemm_bf16x12_nt_m64`, `gemm_bf16x12_nt_tiled`, `gemm_nt_ggml_qk256_gemv`, `gemm_nt_ggml_qk256_tiled`, `gemm_nt_ggml_qk32_gemv`, `gemm_nt_ggml_qk32_tiled`, `logits_gemm_bf16`, `logits_gemm_bf16_cols`, `logits_gemm_bf16_wmma`, `logits_gemm_ggml_qk256_gemv`, `logits_gemm_ggml_qk256_tiled`, `logits_gemm_ggml_qk32_gemv`, `logits_gemm_ggml_qk32_tiled`, `logits_gemm_iqr`, `lora_expand_mm_wmma`, `lora_expand_scalar`, `lora_expand_tiled`, `lora_shrink_scalar`, `lora_shrink_wmma`, `lora_shrink_wmma_q`

## dropped: moe-variants (likely-reuse)

MoE inverse scatter/gather and scored router variants no graphed config selects. 4 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`moe_gather_inv_bf16`, `moe_scatter_inv_i32`, `router_scored_topk_f32`, `router_scored_topk_vl_f32`

## dropped: other-model-media (useless)

conv, SAM/VSA attention, loop-control, plane-copy and similar rows of image/audio/video models no shipped config serves. 41 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`attn_cross_h128_bf16`, `attn_cross_h64_bf16`, `attn_dense_h1024_bf16`, `attn_dense_h1152_bf16`, `attn_dense_h128_bf16`, `attn_dense_h256_bf16`, `attn_dense_h256_gqa2_bf16`, `attn_dense_h256_gqa4_bf16`, `attn_dense_h256_gqa8_bf16`, `attn_dense_h384_bf16`, `attn_dense_h512_bf16`, `attn_dense_h512_gqa2_bf16`, `attn_dense_h512_gqa4_bf16`, `attn_dense_h512_gqa8_bf16`, `attn_dense_h640_bf16`, `attn_dense_h64_bf16`, `attn_dense_h768_bf16`, `attn_dense_h80_bf16`, `attn_dense_h96_bf16`, `attn_dense_ref_h128_bf16`, `attn_umt5_bf16`, `attn_vsa_h128_bf16`, `conv1d_bf16`, `conv2d_nhwc_bf16`, `conv3d_ndhwc_bf16`, `conv_t1d_bf16`, `embed_attn_h128_bf16`, `embed_attn_h64_bf16`, `entry_store_bf16`, `gram_accum_bf16`, `kv_clip_norm_store_bf16`, `kv_clip_norm_store_i8`, `loop_ctl_bf16`, `loop_ctl_blend_bf16`, `plane_copy_bf16`, `qr_l2_clip_bf16`, `sam_attn_bf16`, `scale_rows_bf16`, `softmax_pool_bf16`, `token_map_i32`, `vsa_select_h128_bf16`

## dropped: weight-format-variants (likely-reuse)

MoE GEMM, q-format GEMM and quantiser rows for weight/activation formats no shipped container uses. 33 rows. Configs checked so far: `qwen4-tp2-xtx-iq4r`, `qwen27b-tp3-q8`, `flashnext-tp2xtx` (S13 widens this to every shipped config).

`gated_had_quant_fp8`, `gemm_mxfp4a8_decode`, `gemm_mxfp4a8_decode_shortk`, `gemm_mxfp4a8_gemv`, `gemm_mxfp4a8_gemv_wide`, `gemm_mxfp4a8_nt_m64`, `gemm_mxfp4a8_tiled`, `gemm_w4a16_asym_nt_m64`, `gemm_w4a16_nt_m64`, `gemm_w4a8_nt_m64`, `gemm_w4a8_prefill`, `gemm_w4a8_tiled`, `gemm_w4a8i8_tiled`, `gemm_w5a16_nt_m64`, `gemm_w5a8i8_tiled`, `gemm_w8a16_nt_m64`, `gemm_w8a8_nt_m64`, `gemm_w8a8_tiled`, `moe_gemm_fp8a8`, `moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk256_tiled`, `moe_gemm_ggml_qk32_gemv`, `moe_gemm_ggml_qk32_tiled`, `moe_gemm_i8a8`, `moe_gemm_i8a8_mod4`, `moe_gemm_mxfp4a8`, `moe_gemm_w4a8`, `moe_gemm_w4a8_mod4`, `quant_act_fp8`, `quant_act_fp8_g32`, `quant_cols_fp8_bf16`, `rmsnorm_had_quant_i8g`, `rmsnorm_quant_fp8`
