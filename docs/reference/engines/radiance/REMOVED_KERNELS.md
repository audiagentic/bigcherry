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

Of the [13 rows removed in #2762](../../../evidence/2026-12-13-rum32-d3-2-delete13/README.md),
12 remain retired. PR #2813 restored the fused E4M3 write/read row for Qwen4.
The group-32 FP8 quantiser remains active alongside the removal of the group-128 form.

| Operation and row names | Format and sizes | Card | Reason | Restore point |
| --- | --- | --- | --- | --- |
| `bc_gemm_iqr_nt_m64`, `bc_gemm_iqr_tiled` | IQR, group 128 | gfx1100 | DFlash projections use libr3d. The gfx1201 rows remain. | `60816c994:libr3d-bc/CMakeLists.txt` |
| `gemm_bf16_nt_m16_bc` | BF16, 9–16 rows | gfx1100 | Upstream wins across the measured layouts. | `60816c994:libr3d-bc/dense/dense_gdn_rows.cpp` |
| `gemm_w2a8_nt_bc` | W2A8 | gfx1100 | Upstream `gemm_nt_q_w2a8_halo` won all 26 [draft projection cases](../../../evidence/2026-12-28-glm11-gaps/README.md) in both orders. | `6cb1075d5:libr3d-bc/dense/dense_gdn_rows.cpp` |
| `gemm_i8a8_tiled_bc`, `gemm_i8a8_multi_m16_bc` | INT8 | gfx1100 | The tiled row loses at 2,048 tokens on both layouts. Qwen4 kept its step time with upstream multi and local chained prefetch. | `60816c994:libr3d-bc/dense/i8a8_rows.cpp` |
| `attn_prefill_h128_gqa16_i8_bc`, `attn_decode_h128_gqa16_i8_bc`, `attn_window_h128_gqa16_i8kv_bc` | INT8, head 128 | gfx1100 | Use upstream INT8 rows. Packed 16/8 stays. | `60816c994:libr3d-bc/attention/attn_h128_gqa16_rows.cpp` |
| `attn_prefill_h128_gqa8w_i8_bc` | INT8, head 128 | gfx1100 | Use upstream window prefill. | `60816c994:libr3d-bc/attention/attn_h128_gqa8_rows.cpp` |
| `gated_had_quant_i8g_bc`, `gate_had_quant_iq8r_bc`, `gate_quant_fp8_bc` | INT8 and FP8 | gfx1100 | No production need or no overall advantage. | `60816c994:libr3d-bc/dense/fused_quant_rows.cpp` |
| `gdn_conv_recurrent_update_had_k128_v128_bf16_bc` | Fused GDN | gfx1100 | Qwen4 held 11.20 ms per solo step with upstream GDN and local chained prefetch. | `60816c994:libr3d-bc/dense/dense_gdn_rows.cpp` |
| `kv_store_fp8_bc` | FP8 | gfx1100 | The 27B draft used this row. The upstream store passed the paired check. | `60816c994:libr3d-bc/kv/kv_store_rows.cpp` |
| `r4d_rad_hc_read_p` | BF16 gated residual | gfx1100 | Keep the registration with upstream libr3d callbacks. | `60816c994:libr3d-bc/residual/hc_rows.cpp` |
| `r4d_rad_gdn_chunk_scan` | K128 V128 chunk 64 | gfx1100 | No scan row. The recurrent table now supplies the checked dimensions. | c39fe09ba · libr3d-bc/dense/units.cmake |
| `r4d_attn_paged_h128_gqa2w`, `h128_gqa3`, `h128_gqa4w`, `h256_gqa2` | Paged attention | gfx1100 | Only unregistered launcher and scratch branches referred to these four units. Retain H128 GQA4 and GQA8w. | c39fe09ba · libr3d-bc/attention/units.cmake and native/r4d_attn_paged_h256_gqa6.hip.rw |
| `r4d_rad_gemm_nt_bias` | BF16 vision GEMM | gfx1100 | No descriptor, caller or export in libr3d-bc. The registered m16 launcher still needs m64. | c6abdb904 · libr3d-bc/CMakeLists.txt (`s09_vit_bf16`) |
| `r4d_try_attn_qsa_pair_ghq_i8` | INT8 paired QSA | gfx1100 | The upstream caller requires page 4 at compile time. This unit's GQA8 caller is built for page 16. | c6abdb904 · libr3d-bc/CMakeLists.txt (`attn_qsa_pair_i8`) |
| `r4d_rad_embed_attn`, `r4d_nemotron_scratch`, `r4d_embed_attn_h64_wmma_launch` | BF16 embedding attention, H64 | gfx1100 | Only the unregistered embedding unit calls the H64 launcher. Neither unit has an exported entry point. | c6abdb904 · libr3d-bc/CMakeLists.txt (`r4d_nemotron_bf16`, `r4d_attn_embed_h64_bf16`) |
| `attn_prefill_h256_gqa6_bs4_b16i8`, `attn_decode_h256_gqa6_bs4_b16i8`, `attn_decode_gq_h256_gqa6_bs4_b16i8`, `attn_decode_ghq_h256_gqa6_bs4_b16i8`, `attn_decode_ghq_h256_gqa12_b16i8` | Packed 16/8 attention: H256 GQA6 pages of 4, and the rotated gated GQA12 form | gfx1201 | No layout selected them (the 27B uses pages of 16; Flash-Next gates without rotation) | KSR11 · `a37e21b64:engines/radiance/patches/rad0056_b16i8_kv/bc_kv_rows.h` |
| `bc_gemm_iqr_gated` | Fused gated IQR projection | gfx1100 | No layout used it. Upstream still provides it | #3673 · `2494a627e:kernel-shared/iqr/iqr_rows.cpp` |
| `R4D_IQR_FORMS` | Dense IQR table and other non-trellis formats except 4-bit tables with BF16 scales | gfx1100 | No declared dense weight needs these formats | #3673 · `2494a627e:kernel-shared/iqr/bc_iqr_gemm.hip` |
| `R4D_IQR_FORMS` | Dense IQR trellises except 5-bit computed codes with FP32 row scales | gfx1100 | Expert formats have separate launchers | #3673 · `2494a627e:kernel-shared/iqr/bc_iqr_gemm.hip` |
| `bc_gemm_iqr_gated` | Fused gated IQR projection | gfx1201 | No layout used it. Upstream still provides it | #3673 · `2494a627e:kernel-shared/iqr/iqr_rows.cpp` |
| `R4D_IQR_FORMS` | Dense IQR table and other non-trellis formats except 4-bit tables with BF16 scales | gfx1201 | No declared dense weight needs these formats | #3673 · `2494a627e:kernel-shared/iqr/bc_iqr_gemm.hip` |
| `R4D_IQR_FORMS` | Dense IQR trellises except 5-bit computed codes with FP32 row scales | gfx1201 | Expert formats have separate launchers | #3673 · `2494a627e:kernel-shared/iqr/bc_iqr_gemm.hip` |
| `attn_decode_h128_gqa4_bf16kv_bc`, `attn_decode_h128_gqa8w_i8_bc`, `attn_decode_h256_gqa6_bf16kv_bc` | H128_GQA4_BF16KV · H128_GQA8W_I8 · H256_GQA6_BF16KV | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/attn_decode_rows.cpp` |
| `attn_decode_h256_gqa8_bs4_i8_bc` | H256_GQA8_BS4_I8 | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/attn_gqa8_bs4_rows.cpp` |
| `attn_prefill_h256_gqa8_bs4_i8_bc`, `attn_decode_ghq_h256_gqa8_bs4_i8_bc` | H256_GQA8_BS4_I8, with their unit | gfx1100 | Upstream's rows serve Qwen4 with earlier first tokens (RSC46 arm U) | `6c8152a3b:libr3d-bc/attn_gqa8_bs4_rows.cpp` |
| `embed_attn_bc` | Noncausal vision attention, BF16 H128 | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/grouped_quant_and_gdp_rows.h` |
| `gemm_nt_q_iq8r_halo_tiled_bc`, `logits_gemm_i8_bc` | Tiled IQ8R projection and INT8 output head | gfx1100 | Upstream matched or beat these rows | #3624 · `5d064eaec:libr3d-bc/registry.cpp` |
| `attn_decode_h128_gqa16_bf16kv_bc`, `attn_prefill_h128_gqa16_bf16kv_bc`, `attn_window_h128_gqa16_bf16kv_bc` | H128_GQA16_BF16KV | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/attn_h128_gqa16_rows.cpp` |
| `attn_decode_h128_gqa8_bf16kv_bc`, `attn_prefill_h128_gqa8_bf16kv_bc`, `attn_prefill_h128_gqa8w_bf16kv_bc`, `attn_qrow_h128_gqa8_bf16kv_bc` | H128_GQA8W_BF16KV · H128_GQA8_BF16KV | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/attn_h128_gqa8_rows.cpp` |
| `gemm_i8a8_row_bc`, `gemm_iq8r_tiled_bc` | Single-row INT8 weights and activations, tiled IQ8R projection | gfx1100 | No configured XTX layout selected these rows | #3547 · `af03c82d2:libr3d-bc/i8a8_rows.cpp` |
| `attn_decode_h256_gqa12_fp8kv_bc`, `attn_prefill_h256_gqa12_fp8kv_bc` | H256 GQA12 FP8 | gfx1100 | Flash-Next retired FP8 KV | #3477 · `4ce747920:libr3d-bc/attn_gqa12_rows.cpp` |
| `attn_decode_h256_gqa6_fp8kv_bc` | H256 GQA6 FP8 | gfx1100 | Retired FP8 KV | #3241 · `40ec4ddfc:libr3d-bc/attn_decode_rows.cpp` |
| `attn_prefill_h256_gqa6_fp8_pv8_bc`, `attn_prefill_h256_gqa6_fp8_qk8_bc`, `attn_prefill_h256_gqa6_fp8_qk8pv8_bc`, `attn_prefill_h256_gqa6_fp8kv_bc` | H256 GQA6 FP8 | gfx1100 | Retired FP8 KV | #3241 · `40ec4ddfc:libr3d-bc/attn_prefill_rows.cpp` |
| `gemm_mxfp4a8_decode_bc`, `gemm_mxfp4a8_gemv_bc`, `gemm_mxfp4a8_tiled_bc` | MXFP4 weights, A8 | gfx1100 | Retired 27B q4bc, q6 and q6bc layouts | #2754 · `ecfa5f450:libr3d-bc/wfmt_rows.cpp` |
| `moe_gemm_i8a8_mod4_bc`, `moe_gemm_w4a8i8_mod4_bc` | W4 or INT8 weights, A8 | gfx1100 | No selected mod4 route | #2709 · `ce60941db:libr3d-bc/moe_w4i8_rows.cpp` |
| `attn_decode_h128_gqa2w_bf16kv_bc`, `attn_decode_h128_gqa2w_i8_bc`, `attn_decode_h128_gqa4_i8_bc`, `attn_decode_h128_gqa8w_bf16kv_bc`, `attn_decode_h256_gqa2_bf16kv_bc`, `attn_decode_h256_gqa2_i8_bc`, `attn_decode_h256_gqa6_i8_bc`, `attn_qrow_decode_h256_gqa2_bf16kv_bc`, `attn_qrow_decode_h256_gqa2_i8_bc`, `attn_qrow_h128_gqa8_bf16kv_bc`, `attn_qrow_tree_decode_h256_gqa2_bf16kv_bc`, `attn_qrow_tree_decode_h256_gqa2_i8_bc`, `attn_tree_decode_h256_gqa6_bf16kv_bc`, `attn_tree_decode_h256_gqa6_i8_bc` | H128_GQA2W_BF16KV · H128_GQA2W_I8 · H128_GQA4_I8 · H128_GQA8W_BF16KV · H128_GQA8_BF16KV · H256_GQA2_BF16KV · H256_GQA2_I8 · H256_GQA6_BF16KV · H256_GQA6_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_decode_rows.cpp` |
| `attn_decode_ghq_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_ghq_h256_gqa8_bs4_i4r_bc`, `attn_decode_ghq_h256_gqa8_bs4_i6r_bc`, `attn_decode_gq_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_gq_h256_gqa8_bs4_i4r_bc`, `attn_decode_gq_h256_gqa8_bs4_i6r_bc`, `attn_decode_gq_h256_gqa8_bs4_i8_bc`, `attn_decode_h256_gqa8_bs4_bf16kv_bc`, `attn_decode_h256_gqa8_bs4_i4r_bc`, `attn_decode_h256_gqa8_bs4_i6r_bc`, `attn_prefill_h256_gqa8_bs4_bf16kv_bc`, `attn_prefill_h256_gqa8_bs4_i4r_bc`, `attn_prefill_h256_gqa8_bs4_i6r_bc` | H256_GQA8_BS4_BF16KV · H256_GQA8_BS4_I4R · H256_GQA8_BS4_I6R · H256_GQA8_BS4_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_gqa8_bs4_rows.cpp` |
| `attn_prefill_h256_gqa6_i8_bc` | H256_GQA6_I8 | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/attn_prefill_rows.cpp` |
| `gemm_fp8a8_nt_m16_bc`, `gemm_fp8a8_tiled_bc` | FP8 weights and activations, 16-row and tiled projections | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/fp8a8_rows.cpp` |
| `gemm_i8a8_rb32_tiled_bc`, `gemm_i8a8_rb8_tiled_bc` | INT8 weights and activations, 8-row and 32-row tiled projections | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/i8a8_rows.cpp` |
| `moe_gemm_iqr_mod4_bc` | Routed expert multiplication, IQR weights with mod4 routing | gfx1100 | No shipped graph reached these rows | #2708 · `d9ed0406d:libr3d-bc/moe_iqr_rows.cpp` |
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
| `attn_decode_gq_h256_gqa12_fp8kv_bc` | Gated decode attention, H256 GQA12 FP8 cache | gfx1100 | Upstream handles the gated output | #3236 · `7aa9b67c7:libr3d-bc/attn_gqa12_rows.cpp` |
| `gdn_kkt_solve_k128_c64_bf16_bc`, `gdn_chunk_scan_k128_v128_c64_bf16_bc` | BF16 delta-network solve and scan, K128 V128, 64-token chunks | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/dense_gdn_rows.cpp` |
| `gemm_bf16_nt_bias_tiled_bc`, `gemm_bf16_nt_m64_bc`, `gemm_bf16_nt_tiled_bc` | BF16 matrix projection, tiled with optional bias or M up to 64 | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/dense_gdn_rows.cpp` |
| `qsa_score_bf16_bc` | BF16 attention scoring | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/dense_gdn_rows.cpp` |
| `hc_enter_bf16_bc`, `hc_write_bf16_bc`, `mtp_enter_e4m3_bc` | BF16 stream entry and write, E4M3 draft entry | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/hc_rows.cpp` |
| `moe_scatter_i32_bc` | Expert token scatter with INT32 indices | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/moe_bf16_rows.cpp` |
| `attn_vit_h72_bf16_bc`, `had_quant_act_iq8r_bc` | BF16 vision attention H72 and rotated activation quantisation for IQ8R | gfx1100 | Stock libr3d matched or beat these rows | #2762 · `b4bfe58cb:libr3d-bc/quant_vit_rows.cpp` |
| `moe_gemm_i8a8`, `moe_gemm_i8a8_mod4` | INT8 expert weights and activations, direct and mod4 | gfx1030 | Helper moved to libr2d-bc and libr2d | #2755 · `657e1bd6b:libr2/r2_registry.cpp` |
| `quant_act_fp8_bc`, `rmsnorm_had_quant_i8g_bc` | BF16 to E4M3 activation conversion in groups of 128 and fused RMSNorm, rotation and grouped INT8 quantisation | gfx1100 | Retired 27B q4bc, q6 and q6bc layouts | #2754 · `ecfa5f450:libr3d-bc/wfmt_rows.cpp` |
| `moe_gemm_w4a8_mod4_bc`, `moe_gemm_fp8a8_bc`, `moe_gemm_i8a8_mod4_bc` | Expert projections with W4 or INT8 mod4 weights and A8, or E4M3 weights and activations | gfx1030 | No configured helper dispatches these forms | #2748 · `a239a37b6:libr2d-bc/extra_rows.cpp` |
| `r4d_fused_quant_fp8.v1.9.0.hip.rw`, `r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip.rw`, `r4d_gemm_fp8a8.hip.rw`, `r4d_gemm_iqr.hip.rw`, `r4d_iqr_embed.hip.rw`, `r4d_logits_vocab.hip.rw` | FP8 quantisation and GEMM, BF16 delta scan, IQR projection, embedding and vocabulary head | gfx1100 | Shelved rewrites excluded from the build | #2364 · `2cd398323:libr3/native-shelved/` |
| `bc_hc_read_e4m3_decode`, `bc_hc_read_e4m3_prefill`, `bc_moe_gemm_fp8a8_decode` | E4M3 stream reads for decode and prefill, FP8 expert decode projection | gfx1201 | No configured layout used bc-gfx12 | #2271 · `929abc6fe:bc-gfx12/bc_gfx12_plugin.cpp` |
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
