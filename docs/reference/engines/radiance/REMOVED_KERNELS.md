# Removed Radiance kernels

Search for a row name, format or GPU before writing a replacement. For a restore point,
run `git show REV:PATH` from the repository root. Paths beginning with a component name
are relative to `engines/radiance/components/`. The [patch archive](../../../../engines/radiance/patches/archive/ARCHIVE.md)
records the trials and decisions for archived patches. See also the
[libr3 row disposition](../../../design/radiance-libr3-row-disposition.md).

Check the [component directories](../../../../engines/radiance/components/) for each experimental
library's `rows.toml` first. Rows moved there stay in its inventory. Restore deleted
work in the card's experimental library and measure it again under the
[current rules](KERNEL_LIBRARIES.md). Use old imitation headers only to understand
the algorithm. Add a line here in the same PR that deletes a kernel.

| Operation and row names | Format and sizes | Card | Reason | Restore point |
| --- | --- | --- | --- | --- |
| `attn_decode_h128_gqa4_bf16kv_bc`, `attn_decode_h128_gqa8w_i8_bc`, `attn_decode_h256_gqa6_bf16kv_bc` | H128_GQA4_BF16KV · H128_GQA8W_I8 · H256_GQA6_BF16KV | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/attn_decode_rows.cpp` |
| `attn_decode_h256_gqa8_bs4_i8_bc` | H256_GQA8_BS4_I8 | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/attn_gqa8_bs4_rows.cpp` |
| `embed_attn_bc` | embed attn | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/grouped_quant_and_gdp_rows.h` |
| `gemm_nt_q_iq8r_halo_tiled_bc`, `logits_gemm_i8_bc` | gemm nt q iq8r halo tiled · logits gemm i8 | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/registry.cpp` |
| `attn_decode_h128_gqa16_bf16kv_bc`, `attn_prefill_h128_gqa16_bf16kv_bc`, `attn_window_h128_gqa16_bf16kv_bc` | H128_GQA16_BF16KV | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/attn_h128_gqa16_rows.cpp` |
| `attn_decode_h128_gqa8_bf16kv_bc`, `attn_prefill_h128_gqa8_bf16kv_bc`, `attn_prefill_h128_gqa8w_bf16kv_bc`, `attn_qrow_h128_gqa8_bf16kv_bc` | H128_GQA8W_BF16KV · H128_GQA8_BF16KV | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/attn_h128_gqa8_rows.cpp` |
| `gemm_i8a8_row_bc`, `gemm_iq8r_tiled_bc` | gemm i8a8 row · gemm iq8r tiled | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/i8a8_rows.cpp` |
| `attn_decode_h256_gqa12_fp8kv_bc`, `attn_prefill_h256_gqa12_fp8kv_bc` | H256 GQA12 FP8 | gfx1100 | Flash-Next retired FP8 KV | #3477 · `4ce747920:libr3d-bc/attn_gqa12_rows.cpp` |
| `attn_decode_h256_gqa6_fp8kv_bc` | H256 GQA6 FP8 | gfx1100 | Retired FP8 KV | #3241 · `40ec4ddfc:libr3d-bc/attn_decode_rows.cpp` |
| `attn_prefill_h256_gqa6_fp8_pv8_bc`, `attn_prefill_h256_gqa6_fp8_qk8_bc`, `attn_prefill_h256_gqa6_fp8_qk8pv8_bc`, `attn_prefill_h256_gqa6_fp8kv_bc` | H256 GQA6 FP8 | gfx1100 | Retired FP8 KV | #3241 · `40ec4ddfc:libr3d-bc/attn_prefill_rows.cpp` |
| `gemm_mxfp4a8_decode_bc`, `gemm_mxfp4a8_gemv_bc`, `gemm_mxfp4a8_tiled_bc` | MXFP4 weights, A8 | gfx1100 | Retired 27B q4bc, q6 and q6bc layouts | #2754 · `ecfa5f450:libr3d-bc/wfmt_rows.cpp` |
| `moe_gemm_i8a8_mod4_bc`, `moe_gemm_w4a8i8_mod4_bc` | W4 or INT8 weights, A8 | gfx1100 | No selected mod4 route | #2709 · `ce60941db:libr3d-bc/moe_w4i8_rows.cpp` |
| `attn_decode_h128_gqa2w_bf16kv_bc`, `attn_decode_h128_gqa2w_i8_bc`, `attn_decode_h128_gqa4_i8_bc`, `attn_decode_h128_gqa8w_bf16kv_bc`, `attn_decode_h256_gqa2_bf16kv_bc`, `attn_decode_h256_gqa2_i8_bc`, `attn_decode_h256_gqa6_i8_bc`, `attn_qrow_decode_h256_gqa2_bf16kv_bc`, `attn_qrow_decode_h256_gqa2_i8_bc`, `attn_qrow_h128_gqa8_bf16kv_bc`, `attn_qrow_h128_gqa8_i8_bc`, `attn_qrow_tree_decode_h256_gqa2_bf16kv_bc`, `attn_qrow_tree_decode_h256_gqa2_i8_bc`, `attn_tree_decode_h256_gqa6_bf16kv_bc`, `attn_tree_decode_h256_gqa6_i8_bc` | H128_GQA2W_BF16KV · H128_GQA2W_I8 · H128_GQA4_I8 · H128_GQA8W_BF16KV · H128_GQA8_BF16KV · H128_GQA8_I8 · H256_GQA2_BF16KV · H256_GQA2_I8 · H256_GQA6_BF16KV · H256_GQA6_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_decode_rows.cpp` |
| `attn_decode_ghq_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_ghq_h256_gqa8_bs4_i4r_bc`, `attn_decode_ghq_h256_gqa8_bs4_i6r_bc`, `attn_decode_gq_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_gq_h256_gqa8_bs4_i4r_bc`, `attn_decode_gq_h256_gqa8_bs4_i6r_bc`, `attn_decode_gq_h256_gqa8_bs4_i8_bc`, `attn_decode_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_h256_gqa8_bs4_i4r_bc`, `attn_decode_h256_gqa8_bs4_i6r_bc`, `attn_prefill_h256_gqa8_bs4_bf16kv_bc`, `attn_prefill_h256_gqa8_bs4_i4r_bc`, `attn_prefill_h256_gqa8_bs4_i6r_bc` | H256_GQA8_BS4_BF16KV · H256_GQA8_BS4_I4R · H256_GQA8_BS4_I6R · H256_GQA8_BS4_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_gqa8_bs4_rows.cpp` |
| `attn_prefill_h256_gqa6_i8_bc` | H256_GQA6_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_prefill_rows.cpp` |
| `gemm_fp8a8_nt_m16_bc`, `gemm_fp8a8_tiled_bc` | gemm fp8a8 nt m16 · gemm fp8a8 tiled | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/fp8a8_rows.cpp` |
| `gemm_i8a8_multi_m16_bc`, `gemm_i8a8_rb32_tiled_bc`, `gemm_i8a8_rb8_tiled_bc` | gemm i8a8 multi m16 · gemm i8a8 rb32 tiled · gemm i8a8 rb8 tiled | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/i8a8_rows.cpp` |
| `moe_gemm_iqr_mod4_bc` | moe gemm iqr mod4 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/moe_iqr_rows.cpp` |
| `attn_decode_h256_gqa6_b16f8_bc`, `attn_decode_h256_gqa6_fp8v4_bc`, `attn_decode_h256_gqa6_k6v4_bc`, `attn_prefill_h256_gqa6_b16f8_bc`, `attn_prefill_h256_gqa6_fp8v4_bc`, `attn_prefill_h256_gqa6_k6v4_bc` | H256 GQA6 FP8/V4, K6/V4, BF16/FP8 | gfx1100 | Retired packed KV formats | #2696 · `5f01332b8:libr3d-bc/attn_decode_rows.cpp` |
| `attn_prefill_h256_gqa6_fp8v4_pv8_bc`, `attn_prefill_h256_gqa6_fp8v4_qk8_bc`, `attn_prefill_h256_gqa6_fp8v4_qk8pv8_bc`, `attn_prefill_h256_gqa6_k6v4_pv8_bc`, `attn_prefill_h256_gqa6_k6v4_qk8_bc`, `attn_prefill_h256_gqa6_k6v4_qk8pv8_bc` | H256 GQA6 FP8/V4, K6/V4, BF16/FP8 | gfx1100 | Retired packed KV formats | #2696 · `5f01332b8:libr3d-bc/attn_prefill_rows.cpp` |
| `gdp_chunk_bc` (search `GROUPED_ROW(gdp_chunk,`) | Delta product chunk | gfx1100 | Upstream matched or beat the row | #3624 · `5d064eaec:libr3d-bc/grouped_quant_and_gdp_rows.h` |
| `relu2_clamped_bc` (search `GROUPED_ROW(relu2_clamped,`) | Clamped squared ReLU | gfx1100 | No XTX layout selected it | #3547 · `af03c82d2:libr3d-bc/grouped_quant_and_gdp_rows.h` |
| `bc_embed_lookup_iqr`, `bc_logits_gemm_vocab_iqr` | IQR embedding and vocabulary projection | gfx1201 | No configured layout selected these copies | #3390 · `f2e967e41:libr4d-bc/extra_rows.cpp` |
| `lane_moe_gemv`, `lane_moe_gemv_w4h2` | W4 small expert batches | gfx1100, gfx1201 | Plugin rows serve the small lane | #3062 · `a24d43032:moe-remote/moe_lane_gemm.h` |
| `native_format`, `adopt_expert_form` | Private expert dispatch | gfx1100, gfx1201 | Worker uses engine expert blocks | #3183 · `33153c0a7:moe-remote/moe_remote_gpu.h` |
| `lane_prepare_activation`, `lane_select_tables`, `lane_route_count`, `lane_route_prefix`, `lane_route_scatter`, `lane_front_small` | Expert activation, routing and reduction | gfx1100, gfx1201 | Private lanes no longer used | #3194 · `5bc8f16f5:moe-remote/moe_lane_front.h` |
| `lane_gated_quant` | Expert activation, routing and reduction | gfx1100, gfx1201 | Private lanes no longer used | #3194 · `5bc8f16f5:moe-remote/moe_lane_quant.h` |
| `lane_reduce_tokens` | Expert activation, routing and reduction | gfx1100, gfx1201 | Private lanes no longer used | #3194 · `5bc8f16f5:moe-remote/moe_lane_reduce.h` |
| `gemm_mxfp4a8_bt_gfx11`, `gemm_mxfp4a8_bt2_gfx11` | MXFP4 weights and A8 | gfx1100 | Disabled tile forms | #2272 · `d9e82488f:libr3/native/r4d_gemm_mxfp4a8_tiled.hip.rw` |
| `rad0007_hc_pf2_fp8_down` | FP8 down projection, M=2048 | gfx1201 | 1,203.7 µs against 530.7 µs for BF16 | #1227 · `5208042d1:engines/radiance/patches/archive/rad0007_hc_pf2_fp8_down/` |
| `rad0051_b16_kv_kernels` | BF16 keys, INT8 or FP8 values | gfx1201 | INT8 folded into rad0056, FP8 retired | #3477 · `8bf7b90e8:engines/radiance/patches/archive/rad0051_b16_kv_kernels/` |
| `rad0052_b16_kv_geometries` | Packed KV head geometries | gfx1201 | Active rows folded into rad0056 | #3477 · `8bf7b90e8:engines/radiance/patches/archive/rad0052_b16_kv_geometries/` |
| `rad0053_v4_kv_layouts` | FP8/V4 and K6/V4 | gfx1201 | No shipped layout used it | #3378 · `04cd654ec:engines/radiance/patches/archive/rad0053_v4_kv_layouts/` |
| `rad0054_attn_prefill_fp8` | FP8 prefill, H256 | gfx1201 | FP8 cache retired | #3378 · `04cd654ec:engines/radiance/patches/archive/rad0054_attn_prefill_fp8/` |
| `rad0065_iqr_fused_gfx1201` | Fused IQR prefill tile | gfx1201 | Moved into the owned IQR overlay | #1603 · `358336fae:engines/radiance/patches/archive/rad0065_iqr_fused_gfx1201/` |
| `rad0107_gdn_update_scalar_bound` | GDN scalar bound | gfx1100, gfx1201 | Merged into rad0107_gdn_update_no_spill | #3231 · `6d69a6078:engines/radiance/patches/archive/rad0107_gdn_update_scalar_bound/` |
| `rad0108_gdn_update_scalar_bound_fused_norm` | GDN scalar bound with fused norm | gfx1100, gfx1201 | Merged into rad0107_gdn_update_no_spill | #3231 · `6d69a6078:engines/radiance/patches/archive/rad0108_gdn_update_scalar_bound_fused_norm/` |
| `rad0110_iq8r_multi_row` | IQ8R multi-row GEMM | gfx1201 | No recipe enabled it | #3224 · `c1f40f9fe:engines/radiance/patches/archive/rad0110_iq8r_multi_row/` |
| `rad0123_nck03_mxfp4_scales` | MXFP4 activation scales | gfx1201 | Upstream uses the declared group | #3414 · `4187716ed:engines/radiance/patches/archive/rad0123_nck03_mxfp4_scales/` |
| `rad0124_nck02_sparse_pitch` | Sparse attention page pitch | gfx1201 | Existing pitch covers rounded groups | #3414 · `4187716ed:engines/radiance/patches/archive/rad0124_nck02_sparse_pitch/` |
