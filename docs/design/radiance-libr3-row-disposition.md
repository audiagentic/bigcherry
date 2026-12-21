# libr3 row disposition (RCS29)

A record, not maintained: it was generated while libr3 was being retired (the generator and its checks were removed with the migration;
they are in the history at the tag `rcs29-libr3-restore`).

libr3 registers 591 rows. Every one is exactly one of: moved (129), planned (0),
host-pending (0) or dropped (462).

- **moved**: its twin (the name, or the name with `_bc`) is a libr3d-bc row.
- **planned**: a graphed configuration selects it; the named slice moves it.
- **host-pending**: a host collective row a graphed configuration selects; moves with the collectives slice.
- **dropped**: neither a graph of a configuration that loads libr3 (14 graphed, listed below) nor a recorded gfx1100 helper start selects it.
  The classification is the family's, not the row's: `likely-reuse` (a configuration or model that returns would select it) or `useless` (no served or planned model).

A row is dropped on that evidence only, never on a reading of formats or names: `fixtures/shipped_graph_selections.json` holds every band each graph selects from
libr3 and `fixtures/shipped_helper_selections.json` what the helpers asked for.

Graphed: `flashnext-tp2xtx`, `flashnext-tp2xtx-r9700`, `qwen27b-2xtx`, `qwen27b-tp3-long-q8`, `qwen27b-tp3-long-q8-bf16`, `qwen27b-tp3-long-q8-fp8`, `qwen27b-tp3-q8`, `qwen27b-tp3-q8-capacity`, `qwen4-tp2-xtx-iq4r`.

## Restore point

The tag `rcs29-libr3-restore` is on the last commit that contains libr3. No archive copy is kept in the tree. To bring a dropped row back: check the tag out into a worktree, build its libr3
component (`engines/radiance/components/libr3`), find the row by name in the libr4d unit that registers it, and move it
into libr3d-bc the way the moved rows were moved (class A: the shim and prelude carry it, no source fork; class B only
for a statement rewrite). Add the row to `EXPECTED_ROWS` in the same change.

## Accepted output differences

- `logits_gemm_i8`: `logits_gemm_i8_bc` replaces it and is not bit-equal: relative L2 at most 9.8e-8, largest element 2.1e-7 of the peak (8 cases, 27B IQ8R and Flash-Next); both are 1.6e-3 to 1.8e-3 from libref. Served ABBAs that selected it kept the control's single-stream text (Flash-Next, 27B q8, 27B q6, Qwen4). Accepted 2026-12-08; follow-up RUM45 moves libr4d's row in. Not a blocker for S14.

## moved: moved

moved into libr3d-bc (its twin is a libr3d-bc row). 129 rows.

## dropped: attn-paged-unselected (likely-reuse)

paged attention decode/prefill rows for head dims, GQA factors, KV forms or tree/ahead/sink/anchor/rel variants that no graph of Qwen4, 27B or Flash-Next selects. 242 rows.

`attn_ahead_h256_gqa1_bf16kv`, `attn_ahead_h256_gqa1_i8kv`, `attn_ahead_h256_gqa2_bf16kv`, `attn_ahead_h256_gqa2_i8kv`, `attn_ahead_h256_gqa4_bf16kv`, `attn_ahead_h256_gqa4_i8kv`, `attn_ahead_h256_gqa8_bf16kv`, `attn_ahead_h256_gqa8_i8kv`, `attn_anchor_window_h128_gqa1_bf16kv`, `attn_anchor_window_h128_gqa1_i8kv`, `attn_anchor_window_h128_gqa3_bf16kv`, `attn_anchor_window_h128_gqa3_i8kv`, `attn_anchor_window_h256_gqa1_bf16kv`, `attn_anchor_window_h256_gqa1_i8kv`, `attn_anchor_window_h256_gqa2_bf16kv`, `attn_anchor_window_h256_gqa2_i8kv`, `attn_anchor_window_h256_gqa4_bf16kv`, `attn_anchor_window_h256_gqa4_i8kv`, `attn_anchor_window_h256_gqa8_bf16kv`, `attn_anchor_window_h256_gqa8_i8kv`, `attn_anchor_window_h512_gqa1_bf16kv`, `attn_anchor_window_h512_gqa1_i8kv`, `attn_anchor_window_h512_gqa2_bf16kv`, `attn_anchor_window_h512_gqa2_i8kv`, `attn_anchor_window_h512_gqa4_bf16kv`, `attn_anchor_window_h512_gqa4_i8kv`, `attn_anchor_window_h512_gqa8_bf16kv`, `attn_anchor_window_h512_gqa8_i8kv`, `attn_decode_ghq_h256_gqa12_b16f8`, `attn_decode_ghq_h256_gqa12_b16i8`, `attn_decode_ghq_h256_gqa12_bf16kv`, `attn_decode_ghq_h256_gqa12_fp8kv`, `attn_decode_ghq_h256_gqa12_fp8v4`, `attn_decode_ghq_h256_gqa12_i4r`, `attn_decode_ghq_h256_gqa12_i6r`, `attn_decode_ghq_h256_gqa12_i8`, `attn_decode_ghq_h256_gqa12_k6v4`, `attn_decode_ghq_h256_gqa4_bs4_bf16kv`, `attn_decode_ghq_h256_gqa4_bs4_i4r`, `attn_decode_ghq_h256_gqa4_bs4_i6r`, `attn_decode_ghq_h256_gqa4_bs4_i8`, `attn_decode_ghq_h256_gqa6_bs4_b16f8`, `attn_decode_ghq_h256_gqa6_bs4_b16i8`, `attn_decode_ghq_h256_gqa6_bs4_bf16kv`, `attn_decode_ghq_h256_gqa6_bs4_fp8kv`, `attn_decode_ghq_h256_gqa6_bs4_fp8v4`, `attn_decode_ghq_h256_gqa6_bs4_i4r`, `attn_decode_ghq_h256_gqa6_bs4_i6r`, `attn_decode_ghq_h256_gqa6_bs4_i8`, `attn_decode_ghq_h256_gqa6_bs4_k6v4`, `attn_decode_ghq_h256_gqa8_i8`, `attn_decode_gq_h256_gqa12_b16f8`, `attn_decode_gq_h256_gqa12_b16i8`, `attn_decode_gq_h256_gqa12_bf16kv`, `attn_decode_gq_h256_gqa12_fp8v4`, `attn_decode_gq_h256_gqa12_i4r`, `attn_decode_gq_h256_gqa12_i6r`, `attn_decode_gq_h256_gqa12_i8`, `attn_decode_gq_h256_gqa12_k6v4`, `attn_decode_gq_h256_gqa4_bs4_bf16kv`, `attn_decode_gq_h256_gqa4_bs4_i4r`, `attn_decode_gq_h256_gqa4_bs4_i6r`, `attn_decode_gq_h256_gqa4_bs4_i8`, `attn_decode_gq_h256_gqa6_bs4_b16f8`, `attn_decode_gq_h256_gqa6_bs4_b16i8`, `attn_decode_gq_h256_gqa6_bs4_bf16kv`, `attn_decode_gq_h256_gqa6_bs4_fp8kv`, `attn_decode_gq_h256_gqa6_bs4_fp8v4`, `attn_decode_gq_h256_gqa6_bs4_i4r`, `attn_decode_gq_h256_gqa6_bs4_i6r`, `attn_decode_gq_h256_gqa6_bs4_i8`, `attn_decode_gq_h256_gqa6_bs4_k6v4`, `attn_decode_gq_h256_gqa8_i8`, `attn_decode_h128_gqa16_bf16kv`, `attn_decode_h128_gqa16_i8`, `attn_decode_h128_gqa1_bf16kv`, `attn_decode_h128_gqa1_i8`, `attn_decode_h128_gqa2_bf16kv`, `attn_decode_h128_gqa2_i8`, `attn_decode_h128_gqa7_bf16kv`, `attn_decode_h128_gqa7_i8`, `attn_decode_h128_gqa8_bf16kv`, `attn_decode_h128_gqa8_i8`, `attn_decode_h256_gqa12_b16f8`, `attn_decode_h256_gqa12_b16i8`, `attn_decode_h256_gqa12_bf16kv`, `attn_decode_h256_gqa12_fp8v4`, `attn_decode_h256_gqa12_i4r`, `attn_decode_h256_gqa12_i6r`, `attn_decode_h256_gqa12_i8`, `attn_decode_h256_gqa12_k6v4`, `attn_decode_h256_gqa4_bf16kv`, `attn_decode_h256_gqa4_bs4_bf16kv`, `attn_decode_h256_gqa4_bs4_i4r`, `attn_decode_h256_gqa4_bs4_i6r`, `attn_decode_h256_gqa4_bs4_i8`, `attn_decode_h256_gqa4_i8`, `attn_decode_h256_gqa6_bs4_b16f8`, `attn_decode_h256_gqa6_bs4_b16i8`, `attn_decode_h256_gqa6_bs4_bf16kv`, `attn_decode_h256_gqa6_bs4_fp8kv`, `attn_decode_h256_gqa6_bs4_fp8v4`, `attn_decode_h256_gqa6_bs4_i4r`, `attn_decode_h256_gqa6_bs4_i6r`, `attn_decode_h256_gqa6_bs4_i8`, `attn_decode_h256_gqa6_bs4_k6v4`, `attn_decode_h256_gqa8_bf16kv`, `attn_decode_h256_gqa8_i8`, `attn_prefill_h128_gqa16_bf16kv`, `attn_prefill_h128_gqa16_i8`, `attn_prefill_h128_gqa1_bf16kv`, `attn_prefill_h128_gqa1_i8`, `attn_prefill_h128_gqa2_bf16kv`, `attn_prefill_h128_gqa2_i8`, `attn_prefill_h128_gqa2w_bf16kv`, `attn_prefill_h128_gqa2w_i8`, `attn_prefill_h128_gqa7_bf16kv`, `attn_prefill_h128_gqa7_i8`, `attn_prefill_h128_gqa8_bf16kv`, `attn_prefill_h128_gqa8_i8`, `attn_prefill_h128_gqa8w_bf16kv`, `attn_prefill_h128_gqa8w_i8`, `attn_prefill_h256_gqa12_b16f8`, `attn_prefill_h256_gqa12_b16i8`, `attn_prefill_h256_gqa12_bf16kv`, `attn_prefill_h256_gqa12_fp8v4`, `attn_prefill_h256_gqa12_i4r`, `attn_prefill_h256_gqa12_i6r`, `attn_prefill_h256_gqa12_i8`, `attn_prefill_h256_gqa12_k6v4`, `attn_prefill_h256_gqa1_bf16kv`, `attn_prefill_h256_gqa2_bf16kv`, `attn_prefill_h256_gqa2_i8`, `attn_prefill_h256_gqa4_bf16kv`, `attn_prefill_h256_gqa4_bs4_bf16kv`, `attn_prefill_h256_gqa4_bs4_i4r`, `attn_prefill_h256_gqa4_bs4_i6r`, `attn_prefill_h256_gqa4_bs4_i8`, `attn_prefill_h256_gqa4_i8`, `attn_prefill_h256_gqa6_bs4_b16f8`, `attn_prefill_h256_gqa6_bs4_b16i8`, `attn_prefill_h256_gqa6_bs4_bf16kv`, `attn_prefill_h256_gqa6_bs4_fp8kv`, `attn_prefill_h256_gqa6_bs4_fp8v4`, `attn_prefill_h256_gqa6_bs4_i4r`, `attn_prefill_h256_gqa6_bs4_i6r`, `attn_prefill_h256_gqa6_bs4_i8`, `attn_prefill_h256_gqa6_bs4_k6v4`, `attn_prefill_h256_gqa8_bf16kv`, `attn_prefill_h256_gqa8_i8`, `attn_prefill_h64_gqa4_bf16kv`, `attn_prefill_h64_gqa4_i8`, `attn_qrow_ahead_h256_gqa1_bf16kv`, `attn_qrow_ahead_h256_gqa1_i8kv`, `attn_qrow_ahead_h256_gqa2_bf16kv`, `attn_qrow_ahead_h256_gqa2_i8kv`, `attn_qrow_ahead_h256_gqa4_bf16kv`, `attn_qrow_ahead_h256_gqa4_i8kv`, `attn_qrow_ahead_h256_gqa8_bf16kv`, `attn_qrow_ahead_h256_gqa8_i8kv`, `attn_qrow_h128_gqa16_bf16kv`, `attn_qrow_h128_gqa16_i8kv`, `attn_qrow_h128_gqa1_bf16kv`, `attn_qrow_h128_gqa1_i8kv`, `attn_qrow_h128_gqa4_bf16kv`, `attn_qrow_h128_gqa4_i8kv`, `attn_qrow_h256_gqa1_bf16kv`, `attn_qrow_h256_gqa1_i8kv`, `attn_qrow_h256_gqa2_bf16kv`, `attn_qrow_h256_gqa2_i8kv`, `attn_qrow_h256_gqa4_bf16kv`, `attn_qrow_h256_gqa4_i8kv`, `attn_qrow_h256_gqa8_bf16kv`, `attn_qrow_h256_gqa8_i8kv`, `attn_qrow_h512_gqa16_bf16kv`, `attn_qrow_h512_gqa16_i8kv`, `attn_qrow_h512_gqa1_bf16kv`, `attn_qrow_h512_gqa1_i8kv`, `attn_qrow_h512_gqa2_bf16kv`, `attn_qrow_h512_gqa2_i8kv`, `attn_qrow_h512_gqa4_bf16kv`, `attn_qrow_h512_gqa4_i8kv`, `attn_qrow_h512_gqa8_bf16kv`, `attn_qrow_h512_gqa8_i8kv`, `attn_qrow_tree_h256_gqa1_bf16kv`, `attn_qrow_tree_h256_gqa1_i8kv`, `attn_qrow_tree_h256_gqa2_bf16kv`, `attn_qrow_tree_h256_gqa2_i8kv`, `attn_qrow_tree_h256_gqa4_bf16kv`, `attn_qrow_tree_h256_gqa4_i8kv`, `attn_qrow_tree_h256_gqa8_bf16kv`, `attn_qrow_tree_h256_gqa8_i8kv`, `attn_qrow_tree_h512_gqa1_bf16kv`, `attn_qrow_tree_h512_gqa1_i8kv`, `attn_qrow_tree_h512_gqa2_bf16kv`, `attn_qrow_tree_h512_gqa2_i8kv`, `attn_qrow_tree_h512_gqa4_bf16kv`, `attn_qrow_tree_h512_gqa4_i8kv`, `attn_qrow_tree_h512_gqa8_bf16kv`, `attn_qrow_tree_h512_gqa8_i8kv`, `attn_rel_h128_gqa1_bf16kv`, `attn_rel_h128_gqa1_i8kv`, `attn_rel_h128_gqa2_bf16kv`, `attn_rel_h128_gqa2_i8kv`, `attn_rel_h128_gqa3_bf16kv`, `attn_rel_h128_gqa3_bf16kv_short`, `attn_rel_h128_gqa3_i8kv`, `attn_rel_h128_gqa3_i8kv_short`, `attn_rel_h128_gqa4_bf16kv`, `attn_rel_h128_gqa4_i8kv`, `attn_rel_h128_gqa8_bf16kv`, `attn_rel_h128_gqa8_i8kv`, `attn_window_h128_gqa16_bf16kv`, `attn_window_h128_gqa16_i8kv`, `attn_window_h128_gqa1_bf16kv`, `attn_window_h128_gqa1_i8kv`, `attn_window_h128_gqa4_bf16kv`, `attn_window_h128_gqa4_i8kv`, `attn_window_h256_gqa1_bf16kv`, `attn_window_h256_gqa1_i8kv`, `attn_window_h256_gqa2_bf16kv`, `attn_window_h256_gqa2_i8kv`, `attn_window_h256_gqa4_bf16kv`, `attn_window_h256_gqa4_i8kv`, `attn_window_h256_gqa8_bf16kv`, `attn_window_h256_gqa8_i8kv`, `attn_window_h512_gqa16_bf16kv`, `attn_window_h512_gqa16_i8kv`, `attn_window_h512_gqa1_bf16kv`, `attn_window_h512_gqa1_i8kv`, `attn_window_h512_gqa2_bf16kv`, `attn_window_h512_gqa2_i8kv`, `attn_window_h512_gqa4_bf16kv`, `attn_window_h512_gqa4_i8kv`, `attn_window_h512_gqa8_bf16kv`, `attn_window_h512_gqa8_i8kv`, `attn_window_sink_h128_gqa16_bf16kv`, `attn_window_sink_h128_gqa16_i8kv`, `attn_window_sink_h128_gqa8_bf16kv`, `attn_window_sink_h128_gqa8_i8kv`, `attn_window_sink_h64_gqa8_bf16kv`, `attn_window_sink_h64_gqa8_i8kv`

## dropped: attn-split-variants (likely-reuse)

split-KV partial/merge/combine and prefix-self attention rows; no graphed config selects them. 4 rows.

`attn_combine_h256_f32`, `attn_partial_h256_gqa1_bf16`, `attn_partial_merge_h256_f32`, `attn_prefix_self_h128_bf16`

## dropped: collective-unreached (likely-reuse)

collective rows (all-reduce/gather and the fused norm/quant/hc forms) of wire forms or layouts no graphed config selects. 61 rows.

`ar_gather_2rank`, `ar_gather_3rank`, `ar_gather_4rank`, `ar_gather_4rank_host`, `ar_gather_8rank`, `ar_gather_8rank_host`, `ar_gather_hc_write`, `ar_gather_hc_write_4rank`, `ar_gather_hc_write_4rank_host`, `ar_hc_write`, `ar_hc_write_4rank`, `ar_hc_write_4rank_host`, `ar_ln_had_quant_i8`, `ar_ln_had_quant_i8_host`, `ar_mhc_post_3rank`, `ar_mhc_post_3rank_host`, `ar_mhc_post_4rank`, `ar_mhc_post_4rank_host`, `ar_mhc_post_4rank_ti8`, `ar_mhc_post_4rank_ti8_host`, `ar_mhc_post_collapse_rmsnorm_3rank`, `ar_mhc_post_collapse_rmsnorm_3rank_host`, `ar_mhc_post_collapse_rmsnorm_4rank`, `ar_mhc_post_collapse_rmsnorm_4rank_host`, `ar_mhc_post_collapse_rmsnorm_4rank_ti8`, `ar_mhc_post_collapse_rmsnorm_4rank_ti8_host`, `ar_oneshot_2rank_exact`, `ar_oneshot_2rank_exact_lane`, `ar_oneshot_2rank_exact_lane_host`, `ar_oneshot_2rank_wht6`, `ar_oneshot_2rank_wht6_lane`, `ar_oneshot_3rank_exact`, `ar_oneshot_4rank_exact`, `ar_oneshot_4rank_exact_host`, `ar_oneshot_8rank_exact`, `ar_oneshot_8rank_exact_host`, `ar_rmsnorm_bf16`, `ar_rmsnorm_bf16_host`, `ar_rmsnorm_had_quant_i8g`, `ar_rmsnorm_had_quant_i8g_host`, `ar_rmsnorm_had_quant_iq8r`, `ar_rmsnorm_quant_fp8`, `ar_rmsnorm_quant_fp8_host`, `ar_rmsnorm_quant_i8`, `ar_rmsnorm_quant_i8_4rank`, `ar_rmsnorm_quant_i8_4rank_host`, `ar_rmsnorm_quant_i8_host`, `ar_rmsnorm_quant_i8g`, `ar_rmsnorm_quant_i8g_host`, `ar_twoshot_3rank_exact`, `ar_twoshot_3rank_ti8`, `ar_twoshot_3rank_ti8_host`, `ar_twoshot_4rank_exact`, `ar_twoshot_4rank_exact_host`, `ar_twoshot_4rank_exact_lane`, `ar_twoshot_4rank_exact_lane_host`, `ar_twoshot_4rank_ti8`, `ar_twoshot_4rank_ti8_host`, `ar_twoshot_4rank_ti8_lane`, `ar_twoshot_4rank_ti8_lane_host`, `ar_twoshot_8rank_exact`

## dropped: deepseek-rows (likely-reuse)

DeepSeek-4.1 rows (mHC, DSA, HCA, VHA, index, sparse sink, vit/pack); same condition as the MLA rows (RUM22). 27 rows.

`attn_res_mix3_bf16`, `attn_res_mix4_bf16`, `ds41_attn_sparse_sink_d512_bf16`, `ds41_index_candidates`, `ds41_index_score_d128_bf16`, `ds41_index_topk`, `ds41_pack3x3_bf16`, `ds41_rope_rows_bf16`, `ds41_span_rows_bf16`, `ds41_vit_rope2d_bf16`, `dsa_index_store_fp8`, `dsa_score_fp8`, `dsa_token_score_fp8`, `dsa_token_select_i32`, `dspark_walk_step_f32`, `hc_project_bf16`, `hca_attn_bf16`, `hca_compress_bf16`, `mhc_collapse_bf16`, `mhc_collapse_rmsnorm_bf16`, `mhc_mix_bf16`, `mhc_post_collapse_rmsnorm_bf16`, `mtp_enter_bf16`, `stream_gate_add_bf16`, `vha_postmix_bf16`, `vha_postmix_finish_bf16`, `vha_postmix_partial_bf16`

## dropped: gdn-tree-variants (likely-reuse)

gated delta-net tree-speculation variants; no graphed config selects them. 2 rows.

`gdn_conv_recurrent_update_had_tree_k128_v128_bf16`, `gdn_conv_recurrent_update_tree_k128_v128_bf16`

## dropped: kv-rope-variants (likely-reuse)

KV store, qk-norm/rope/gate store and round-trip variants for KV forms or geometries no graphed config selects. 29 rows.

`kv_store_b16f8`, `kv_store_b16i8`, `kv_store_fp8v4`, `kv_store_i4r`, `kv_store_i6r`, `kv_store_k6v4`, `kv_store_page16_b16f8`, `kv_store_page16_fp8v4`, `kv_store_page16_k6v4`, `kv_store_streamed_fp8`, `kv_store_streamed_i4r`, `kv_store_streamed_i6r`, `qk_norm_rope_gate_kv_store_b16f8`, `qk_norm_rope_gate_kv_store_b16i8`, `qk_norm_rope_gate_kv_store_fp8v4`, `qk_norm_rope_gate_kv_store_i4r`, `qk_norm_rope_gate_kv_store_i6r`, `qk_norm_rope_gate_kv_store_k6v4`, `qk_norm_rope_gate_kv_store_page16_b16f8`, `qk_norm_rope_gate_kv_store_page16_fp8v4`, `qk_norm_rope_gate_kv_store_page16_k6v4`, `qk_norm_rope_gate_kv_store_streamed_i4r`, `qk_norm_rope_gate_kv_store_streamed_i6r`, `quant_roundtrip_fp4_bf16`, `quant_roundtrip_fp8_bf16`, `rmsnorm_rope_roundtrip_fp4_bf16`, `rmsnorm_rope_roundtrip_fp8_bf16`, `rope_rows_roundtrip_fp4_bf16`, `rope_rows_roundtrip_fp8_bf16`

## dropped: mla-attention (likely-reuse)

MLA attention rows; DeepSeek attention returns with graph/recon when its config exists (RUM22, S13 list). 15 rows.

`mla_attn_bf16`, `mla_attn_fp8kv`, `mla_attn_matrix_bf16`, `mla_attn_matrix_fp8kv`, `mla_attn_paged_bf16`, `mla_attn_paged_tile_bf16`, `mla_attn_rows_bf16`, `mla_attn_rows_fp8kv`, `mla_attn_sparse_bf16`, `mla_attn_sparse_i8`, `mla_expand_paged_bf16`, `mla_expand_rows_bf16`, `mla_gate_slice_bf16`, `mla_project_bf16`, `mla_q_pack_bf16`

## dropped: model-format-other (useless)

ggml-format GEMM, logits, embed-lookup and LoRA rows of other containers; Qwen logits are the hand row logits_gemm_i8_bc. 15 rows.

`embed_lookup_planes_bf16`, `gemm_bf16_nt_multi`, `gemm_bf16x12_nt_m16`, `gemm_bf16x12_nt_m64`, `gemm_bf16x12_nt_tiled`, `logits_gemm_bf16`, `logits_gemm_bf16_cols`, `logits_gemm_bf16_wmma`, `logits_gemm_iqr`, `lora_expand_mm_wmma`, `lora_expand_scalar`, `lora_expand_tiled`, `lora_shrink_scalar`, `lora_shrink_wmma`, `lora_shrink_wmma_q`

## dropped: moe-variants (likely-reuse)

MoE inverse scatter/gather and scored router variants no graphed config selects. 4 rows.

`moe_gather_inv_bf16`, `moe_scatter_inv_i32`, `router_scored_topk_f32`, `router_scored_topk_vl_f32`

## dropped: other-model-media (useless)

conv, SAM/VSA attention, loop-control, plane-copy and similar rows of image/audio/video models no shipped config serves. 41 rows.

`attn_cross_h128_bf16`, `attn_cross_h64_bf16`, `attn_dense_h1024_bf16`, `attn_dense_h1152_bf16`, `attn_dense_h128_bf16`, `attn_dense_h256_bf16`, `attn_dense_h256_gqa2_bf16`, `attn_dense_h256_gqa4_bf16`, `attn_dense_h256_gqa8_bf16`, `attn_dense_h384_bf16`, `attn_dense_h512_bf16`, `attn_dense_h512_gqa2_bf16`, `attn_dense_h512_gqa4_bf16`, `attn_dense_h512_gqa8_bf16`, `attn_dense_h640_bf16`, `attn_dense_h64_bf16`, `attn_dense_h768_bf16`, `attn_dense_h80_bf16`, `attn_dense_h96_bf16`, `attn_dense_ref_h128_bf16`, `attn_umt5_bf16`, `attn_vsa_h128_bf16`, `conv1d_bf16`, `conv2d_nhwc_bf16`, `conv3d_ndhwc_bf16`, `conv_t1d_bf16`, `embed_attn_h128_bf16`, `embed_attn_h64_bf16`, `entry_store_bf16`, `gram_accum_bf16`, `kv_clip_norm_store_bf16`, `kv_clip_norm_store_i8`, `loop_ctl_bf16`, `loop_ctl_blend_bf16`, `plane_copy_bf16`, `qr_l2_clip_bf16`, `sam_attn_bf16`, `scale_rows_bf16`, `softmax_pool_bf16`, `token_map_i32`, `vsa_select_h128_bf16`

## dropped: weight-format-variants (likely-reuse)

MoE GEMM, q-format GEMM and quantiser rows for weight/activation formats not selected by the RCS29 shipped-configuration graph survey. 20 rows remain dropped; the two Qwen4 IQ8R int8 MoE rows were later revived (see below).

`gemm_mxfp4a8_decode_shortk`, `gemm_mxfp4a8_gemv_wide`, `gemm_mxfp4a8_nt_m64`, `gemm_w4a16_asym_nt_m64`, `gemm_w4a16_nt_m64`, `gemm_w4a8_nt_m64`, `gemm_w4a8_prefill`, `gemm_w4a8_tiled`, `gemm_w4a8i8_tiled`, `gemm_w5a16_nt_m64`, `gemm_w5a8i8_tiled`, `gemm_w8a16_nt_m64`, `gemm_w8a8_nt_m64`, `gemm_w8a8_tiled`, `moe_gemm_fp8a8`, `moe_gemm_mxfp4a8`, `moe_gemm_w4a8_mod4`, `quant_act_fp8_g32`, `quant_cols_fp8_bf16`, `rmsnorm_quant_fp8`

### Qwen4 experimental IQ8R correction (2026-12-09)

The original RCS29 shipped-configuration survey did not include the ENG11
experimental Qwen4 IQ8R DFlash2 whole-expert graph. Its historical graph
selected `libr3/moe_gemm_i8a8` for **80 device bands** (and no other `libr3`
row), so the two previously dropped upstream rows
`moe_gemm_i8a8` and `moe_gemm_i8a8_mod4` are now declared in
`libr3d-bc` as `moe_gemm_i8a8_bc` and `moe_gemm_i8a8_mod4_bc`.
Their implementation is the existing upstream `r4d_moe.hip` built through
the existing gfx1100 shim. Pinned row/constraint/launcher ABI descriptors
and concurrent/chain contracts are compared by the
`test_moe_w4i8_in_libr3d_bc` test with the refreshed upstream fixture.
The retired `libr3` library is **not** reintroduced; Qwen4 arm generation
uses `libr4d-bc,libr3d-bc,libr3moe,libref` in that order.

## libr3d-bc unreached rows

RUM32 D3-2b slice 1 removes these 39 rows with `graph_bands == 0` and
`helper_configs == []` in `docs/evidence/2026-12-11-rum32-d3-0-coverage/matrix.json`.
The other 12 candidates were already retired and are skipped.
Restore point (commit before this change): `a39968958a34acf77421377af31091cdcae4d47d`.

- `attn_decode_ghq_h256_gqa8_bs4_bf16kv_bc`
- `attn_decode_ghq_h256_gqa8_bs4_i4r_bc`
- `attn_decode_ghq_h256_gqa8_bs4_i6r_bc`
- `attn_decode_gq_h256_gqa8_bs4_bf16kv_bc`
- `attn_decode_gq_h256_gqa8_bs4_i4r_bc`
- `attn_decode_gq_h256_gqa8_bs4_i6r_bc`
- `attn_decode_gq_h256_gqa8_bs4_i8_bc`
- `attn_decode_h128_gqa2w_bf16kv_bc`
- `attn_decode_h128_gqa2w_i8_bc`
- `attn_decode_h128_gqa4_i8_bc`
- `attn_decode_h128_gqa8w_bf16kv_bc`
- `attn_decode_h256_gqa2_bf16kv_bc`
- `attn_decode_h256_gqa2_i8_bc`
- `attn_decode_h256_gqa6_i8_bc`
- `attn_decode_h256_gqa8_bs4_bf16kv_bc`
- `attn_decode_h256_gqa8_bs4_i4r_bc`
- `attn_decode_h256_gqa8_bs4_i6r_bc`
- `attn_prefill_h256_gqa6_i8_bc`
- `attn_prefill_h256_gqa8_bs4_bf16kv_bc`
- `attn_prefill_h256_gqa8_bs4_i4r_bc`
- `attn_prefill_h256_gqa8_bs4_i6r_bc`
- `attn_qrow_decode_h256_gqa2_bf16kv_bc`
- `attn_qrow_decode_h256_gqa2_i8_bc`
- `attn_qrow_h128_gqa8_bf16kv_bc`
- `attn_qrow_h128_gqa8_i8_bc`
- `attn_qrow_tree_decode_h256_gqa2_bf16kv_bc`
- `attn_qrow_tree_decode_h256_gqa2_i8_bc`
- `attn_tree_decode_h256_gqa6_bf16kv_bc`
- `attn_tree_decode_h256_gqa6_i8_bc`
- `gemm_fp8a8_nt_m16_bc`
- `gemm_fp8a8_tiled_bc`
- `gemm_i8a8_multi_m16_bc`
- `gemm_i8a8_rb32_tiled_bc`
- `gemm_i8a8_rb8_tiled_bc`
- `moe_gemm_i8a8_mod4_bc`
- `moe_gemm_iqr_mod4_bc`
- `moe_gemm_w4a8_bc`
- `moe_gemm_w4a8i8_mod4_bc`

The FP8 GEMM table and its HIP wrapper are removed completely. The four
attention geometry wrappers remain: upstream’s shared `decode_scratch`
dispatcher references all four scratch-byte functions even for retained rows.
The compiled dispatcher has relocations to the h128/gqa2w and h256/gqa2
functions, so those units are shared dependencies, not exclusive dropped-row
wrappers. Upstream text is unchanged.

## Restored for Muse Glimmer (GLM05)

Eight rows return to libr3d-bc from libr4d's own descriptors, in `attn_h128_gqa8_rows.cpp`; none of them was a libr3 row, and none is a new kernel.
The window prefill rows and the query-row body are registrations over units libr3d-bc already compiled (`r4d_attn_paged_h128_gqa8w`,
`r4d_attn_paged_h256_gqa6`); the global prefill and decode rows need one more unit, `r4d_attn_paged_gqa8.hip` as upstream builds it, through the
same shim headers (`units/attn_h128_gqa8.hip`). The query-row rows are registered under `attn_paged` and start at `q_len` 9 so a verify of 9 to 16
positions has an answer on gfx1100; libr4d serves the same body under `attn_paged_qrow`, which no Glimmer block asks for.
- `attn_prefill_h128_gqa8_i8_bc`, `attn_prefill_h128_gqa8_bf16kv_bc`
- `attn_decode_h128_gqa8_i8_bc`, `attn_decode_h128_gqa8_bf16kv_bc` (chain 2, as libr4d's chain list)
- `attn_prefill_h128_gqa8w_i8_bc`, `attn_prefill_h128_gqa8w_bf16kv_bc`
- `attn_qrow_h128_gqa8_i8_bc`, `attn_qrow_h128_gqa8_bf16kv_bc` (op `attn_paged`, `q_len` 9 to 16)

The two query-row rows were in the 39 removed above for `graph_bands == 0`; the matrix predates Glimmer, and `test_libr3d_bc_skeleton` lists them as
asked for by a model the matrix does not hold.
## Restored for Muse Glimmer at two ranks (GLM02)

Six rows return to libr3d-bc from libr4d's own descriptors, in `attn_h128_gqa16_rows.cpp`: two ranks put one kv head and its 16 query heads on each card, so
the local ratio is 16, not the 8 of GLM05's three-rank layout. None was a libr3 row and none is a new kernel; two more units are compiled through the same
shim headers, libr4d's text unchanged: `r4d_attn_paged_h128_gqa16.hip` (`units/attn_h128_gqa16.hip`, its head_dim 128 leg only) and
`r4d_attn_paged_window.hip` (`units/attn_window.hip`, every geometry the unit builds; only the h128 gqa 16 rows are registered). Decode takes `q_len` up to 8
(a workgroup holds 128 query rows); the window row, any window and any `q_len`, serves the sliding layers and the global layers' verify of 9 to 16 positions.
None of these rows is chained in libr4d.
- `attn_prefill_h128_gqa16_i8_bc`, `attn_prefill_h128_gqa16_bf16kv_bc`
- `attn_decode_h128_gqa16_i8_bc`, `attn_decode_h128_gqa16_bf16kv_bc`
- `attn_window_h128_gqa16_i8kv_bc`, `attn_window_h128_gqa16_bf16kv_bc`

## NCK03 experimental additions

These gfx1100 rows are opt-in ports from libr4d. They leave the historical libr3 counts above
unchanged. See [Nano preflight](../evidence/2026-12-21-nck06-tp3/README.md) for the link check.
Device selection and parity are pending for every entry.

| Registered name | Family | Disposition |
|---|---|---|
| `gdp_update_nck_bc` | gdn | nck06-tp3 only |
| `gdp_chunk_nck_bc` | gdn | nck06-tp3 only |
| `gdp_gate_norm_had_quant_i8g_nck_bc` | quant | nck06-tp3 only |
| `relu2_clamped_nck_bc` | elem | nck06-tp3 only |
| `relu2_clamped_quant_fp8_nck_bc` | quant | nck06-tp3 only |
| `relu2_clamped_had_quant_i8g_nck_bc` | quant | nck06-tp3 only |
| `quant_act_fp8_nck_bc` | quant | nck06-tp3 only |
| `wres_read_nck_bc` | norm | nck06-tp3 only |
| `wres_read_had_quant_i8g_nck_bc` | quant | nck06-tp3 only |
| `wres_read_had_quant_i8g_dual_nck_bc` | quant | nck06-tp3 only |
| `wres_write_nck_bc` | norm | nck06-tp3 only |
| `embed_attn_nck_bc` | attn | nck06-tp3 only |
| `router_sigmoid_gemm_topk_scatter_nck_bc` | moe | nck06-tp3 only |
| `moe_scatter_inv_nck_bc` | moe | nck06-tp3 only |
| `moe_gather_inv_nck_bc` | moe | nck06-tp3 only |
| `moe_gemm_mxfp4a8_nck_bc` | moe | Nano top-10 group-32 up and down |
| `moe_mxfp4_relu2_fp8_nck_bc` | moe | Nano fused up, squared ReLU and E4M3 quantization |
