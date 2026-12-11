# RUM32 D2-0: libr2 gfx1030 inventory (card-free)

## Baseline and method

At the Radiance 2.9.0 pin (`acd90986892f8c6da16342989a24fc4850191d2a`, plugin ABI 50),
`components/libr2` builds the six `libr4d` units named in `units.txt` through generated
wrappers that include `r3_compat.h`, the gfx1030 `r3_mma16.h` and the generated copy of each unit.
`r4d_rows.cpp` is compiled with public registry symbols renamed `r4d_up_*`; the
`r2_registry.cpp` live table excludes stub launches and adds `moe_gemm_w4a8_rows`.
`r2_i8_tile.h` provides the RDNA2 signed-int8 `v_dot4` tile (its separate
`r2_i8_tile_test.hip` does not export serving rows). The owned
`r2_w4_rows.hip` / `r2_w4_rows_contract.cpp` add and guard the one W4
many-row dispatch; they are not upstream `libr2d` rows.
Exactly 61 ABI-50 device rows were enumerated card-free from a previously built `libr2.so`
using `rad_kernel_count`/`rad_kernel_at`, without opening the plugin or issuing a kernel.
A fresh build of untouched upstream `libr2d.so` at the same pin exported **34 device rows**
and was likewise counted without invoking `rad_plugin_open` or issuing kernels.
That pre-existing binary is **an inventory sample, not a same-tree released row/selection receipt**:
its exact patch composition and row-by-row issued behavior have not been revalidated here.
Every table row is an exported row; **not** evidence a helper selected or issued it.

Source paths in the table are relative to `engines/radiance/components` for `libr2/...`
and to the pinned upstream tree for `libr4d/...`. `r4d_ggml_wmma.hip` is a
required built unit for the GGML family, not a separate plugin row table.
All copied upstream rows also pass through the renamed upstream registry; the
wait-counter textual rule affects `r4d_fused_quant.hip` at the pinned source.

## Every exported row

Native comparisons are **op/format candidates only**, not layout, output, launch,
scratch or issue equivalence. `none` is only absence from native `libr2d`, not a
claim about other providers or card reach. Generic coverage and ABI admission need
their own D2-2 checks. The constraint column is taken from each built row and includes
the actual geometry/format predicate, not an inference from its name.

| Exported row / op | Geometry and format (row constraints) | Compiled unit and method | Native `libr2d` | Admitted/helper reach |
|---|---|---|---|---|
| `kv_store_page16_b16f8`<br>`kv_store` | head_dim=256, block_size=16, kv_dtypeinbf16_fp8 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_page16_b16i8`<br>`kv_store` | head_dim=256, block_size=16, kv_dtypeinbf16_i8 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_page16_fp8v4`<br>`kv_store` | head_dim=256, block_size=16, kv_dtypeinfp8_v4 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_page16_k6v4`<br>`kv_store` | head_dim=256, block_size=16, kv_dtypeink6_v4 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_b16f8`<br>`kv_store` | head_dim=256, block_size=4, kv_dtypeinbf16_fp8 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_b16i8`<br>`kv_store` | head_dim=256, block_size=4, kv_dtypeinbf16_i8 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_fp8v4`<br>`kv_store` | head_dim=256, block_size=4, kv_dtypeinfp8_v4 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_k6v4`<br>`kv_store` | head_dim=256, block_size=4, kv_dtypeink6_v4 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `gemm_nt_ggml_qk256_gemv`<br>`gemm_nt_ggml` | M>=1, M<=16, N>=1, K>=256, K%256, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `gemm_nt_ggml_qk32_gemv`<br>`gemm_nt_ggml` | M>=1, M<=16, N>=1, K>=32, K%32, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `gemm_nt_ggml_qk256_tiled`<br>`gemm_nt_ggml` | M>=1, N>=1, K>=256, K%256, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `gemm_nt_ggml_qk32_tiled`<br>`gemm_nt_ggml` | M>=1, N>=1, K>=32, K%32, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `moe_gemm_ggml_qk256_gemv`<br>`moe_gemm_ggml` | M>=1, M<=16, N>=1, K>=256, K%256, n_expert>=1, n_expert<=1024, top_k>=1, a_orderintoken sorted, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | IQ2-XXS |
| `moe_gemm_ggml_qk32_gemv`<br>`moe_gemm_ggml` | M>=1, M<=16, N>=1, K>=32, K%32, n_expert>=1, n_expert<=1024, top_k>=1, a_orderintoken sorted, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | other GGML |
| `moe_gemm_ggml_qk256_tiled`<br>`moe_gemm_ggml` | M>=1, N>=1, K>=256, K%256, n_expert>=1, n_expert<=1024, top_k>=1, a_orderintoken sorted, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | IQ2-XXS |
| `moe_gemm_ggml_qk32_tiled`<br>`moe_gemm_ggml` | M>=1, N>=1, K>=32, K%32, n_expert>=1, n_expert<=1024, top_k>=1, a_orderintoken sorted, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | other GGML |
| `logits_gemm_ggml_qk256_gemv`<br>`logits_gemm_ggml` | M>=1, M<=16, n_vocab>=1, n_embd>=256, n_embd%256, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `logits_gemm_ggml_qk32_gemv`<br>`logits_gemm_ggml` | M>=1, M<=16, n_vocab>=1, n_embd>=32, n_embd%32, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `logits_gemm_ggml_qk256_tiled`<br>`logits_gemm_ggml` | M>=1, n_vocab>=1, n_embd>=256, n_embd%256, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `logits_gemm_ggml_qk32_tiled`<br>`logits_gemm_ggml` | M>=1, n_vocab>=1, n_embd>=32, n_embd%32, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `embed_lookup_ggml_qk256`<br>`embed_lookup_ggml` | M>=1, n_vocab>=1, n_embd>=256, n_embd%256, typeinq5_K q6_K iq2_xxs iq1_s iq3_xxs, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `embed_lookup_ggml_qk32`<br>`embed_lookup_ggml` | M>=1, n_vocab>=1, n_embd>=32, n_embd%32, typeinq8_0 iq4_nl, dtypeinbf16 | `libr4d/r4d_ds41_ggml.hip + r4d_ggml_wmma.hip`<br>two .rw hunks + copied include | none in libr2d | not established in helper |
| `kv_store_fp8`<br>`kv_store` | block_size>=1, kv_dtypeinfp8_e4m3 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_i4r`<br>`kv_store` | block_size>=1, head_dim%64, head_dim<=256, kv_dtypeini4r | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_i6r`<br>`kv_store` | block_size>=1, head_dim%64, head_dim<=256, kv_dtypeini6r | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_streamed_fp8`<br>`kv_store_streamed` | block_size>=1, kv_dtypeinfp8_e4m3, head_dim%4 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_streamed_i4r`<br>`kv_store_streamed` | block_size>=1, head_dim%64, head_dim<=256, kv_dtypeini4r | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `kv_store_streamed_i6r`<br>`kv_store_streamed` | block_size>=1, head_dim%64, head_dim<=256, kv_dtypeini6r | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | none in libr2d | not established in helper |
| `logits_gemm_bf16`<br>`logits_gemm` | n_embd%8, dtypeinbf16 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | partial: r2d_logits_gemm_bf16 (n_embd <= 2048) | not established in helper |
| `logits_gemm_bf16_cols`<br>`logits_gemm` | n_embdin256 4096 5120, dtypeinbf16 | `libr4d/r4d_model_bf16.hip`<br>copied + registry rename | partial: r2d_logits_gemm_bf16 (n_embd <= 2048) | not established in helper |
| `gemm_bf16_nt_multi`<br>`gemm_nt_multi` | M>=1, K%16, N0>=1, dtypeinbf16 | `libr4d/r4d_rows.cpp`<br>copied + registry rename (host wrapper) | none in libr2d | not established in helper |
| `scale_rows_bf16`<br>`scale_rows` | M>=1, n>=1, dtypeinbf16 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | possible helper prep; unproven |
| `router_gemm_topk_scatter_bf16`<br>`router_gemm_topk_scatter` | M>=1, M<=64, K%16, n_expert>=1, n_expert<=512, top_k>=1, top_k<=32, dtypeinbf16 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | candidate: r2d_router_gemm_topk_scatter_bf16 | helper common |
| `moe_scatter_i32`<br>`moe_scatter` | M>=1, n_expert>=1, n_expert<=512, top_k>=1 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | candidate: r2d_moe_scatter_i32 | helper common |
| `moe_scatter_inv_i32`<br>`moe_scatter_inv` | M>=1, n_expert>=1, n_expert<=512, top_k>=1 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | helper common |
| `moe_gemm_w4a8`<br>`moe_gemm_q` | M>=1, N%64, K%128, n_expert>=1, n_expert<=65536, top_k>=1, group=128, dtypeinw4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | W4NL64 |
| `moe_gemm_w4a8_mod4`<br>`moe_gemm_q_mod4` | M>=1, N%64, K%128, n_expert>=1, n_expert<=65536, top_k>=1, group=128, dtypeinw4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | W4NL64 |
| `moe_gemm_fp8a8`<br>`moe_gemm_q` | M>=1, N%64, K%128, n_expert>=1, n_expert<=65536, top_k>=1, group=128, dtypeinfp8a8 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | non-admitted FP8 |
| `moe_gemm_i8a8`<br>`moe_gemm_q` | M>=1, N%64, K%128, n_expert>=1, n_expert<=65536, top_k>=1, group=128, dtypeini8a8 i8a8h, a_groupin128 256 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | IQ8R |
| `moe_gemm_i8a8_mod4`<br>`moe_gemm_q_mod4` | M>=1, N%64, K%128, n_expert>=1, n_expert<=65536, top_k>=1, group=128, dtypeini8a8 i8a8h, a_groupin128 256 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | IQ8R |
| `moe_gemm_bf16`<br>`moe_gemm` | M>=1, N%64, K%64, n_expert>=1, n_expert<=65536, top_k>=1, dtypeinbf16 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | candidate: r2d_moe_gemm_bf16 | BF16 helper (not admitted) |
| `moe_gather_bf16`<br>`moe_gather` | M>=1, n>=1, top_k>=1, dtypeinbf16 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | candidate: r2d_moe_gather_bf16 | helper common |
| `moe_gather_inv_bf16`<br>`moe_gather_inv` | M>=1, n>=1, top_k>=1, dtypeinbf16 | `libr4d/r4d_moe.hip`<br>one .rw hunk + copied include | none in libr2d | helper common |
| `had_quant_act_fp8`<br>`had_quant_act_fp8` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | none in libr2d | W4NL64 activation |
| `quant_act_fp8`<br>`quant_act_fp8` | n%4, group=128, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | none in libr2d | possible helper prep; unproven |
| `quant_act_fp8_g32`<br>`quant_act_fp8` | n%32, group=32, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | none in libr2d | possible helper prep; unproven |
| `quant_act_i8g`<br>`quant_act_i8g` | n%4, group=128, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | none in libr2d | possible helper prep; unproven |
| `had_quant_act_i8g`<br>`had_quant_act_i8g` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | candidate: r2d_had_quant_act_i8g/_g128 (check scale/rotation) | possible helper prep; unproven |
| `had_quant_act_iq8r`<br>`had_quant_act_i8g` | n%256, group=256, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | candidate: r2d_had_quant_act_i8g/_g128 (check scale/rotation) | IQ8R activation |
| `rmsnorm_quant_fp8`<br>`rmsnorm_quant_fp8` | n%4, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | none in libr2d | possible helper prep; unproven |
| `rmsnorm_had_quant_i8g`<br>`rmsnorm_had_quant_i8g` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | no: native only group=256 | possible helper prep; unproven |
| `rmsnorm_had_quant_iq8r`<br>`rmsnorm_had_quant_i8g` | n%256, group=256, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | candidate: r2d_rmsnorm_had_quant_i8g (check scale/rotation) | IQ8R activation |
| `gated_quant_fp8`<br>`gated_quant_fp8` | n%4, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | none in libr2d | possible helper prep; unproven |
| `gated_had_quant_fp8`<br>`gated_had_quant_fp8` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | none in libr2d | possible helper prep; unproven |
| `gated_had_quant_i8g`<br>`gated_had_quant_i8g` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | no: native only group=256 | possible helper prep; unproven |
| `gated_had_quant_iq8r`<br>`gated_had_quant_i8g` | n%256, group=256, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | candidate: r2d_gated_had_quant_i8g (check scale/rotation) | IQ8R activation |
| `gate_quant_fp8`<br>`gate_quant_fp8` | n%4, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | none in libr2d | possible helper prep; unproven |
| `gate_had_quant_i8g`<br>`gate_had_quant_i8g` | n%128, group=128, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | no: native only group=256 | possible helper prep; unproven |
| `gate_had_quant_iq8r`<br>`gate_had_quant_i8g` | n%256, group=256, dtypeinbf16 | `libr4d/r4d_fused_quant.hip`<br>copied + wait-counter rewrite + registry rename | candidate: r2d_gate_had_quant_i8g (check scale/rotation) | IQ8R activation |
| `quant_cols_fp8_bf16`<br>`quant_cols_fp8` | n%8, dtypeinbf16 | `libr4d/r4d_quant_act_fp8.hip`<br>copied + registry rename | none in libr2d | possible helper prep; unproven |
| `moe_gemm_w4a8_rows`<br>`moe_gemm_q` | M>=1, M<=4096, N%256, K%128, n_expert>=1, n_expert<=512, top_k>=1, top_k<=16, group=128, dtypeinw4nl64a8h | `libr2/r2_w4_rows.hip`<br>owned native + registry | none in libr2d | W4NL64 |

## Format and configuration reach

- `engines/radiance/archs.yaml`: `gfx1030` remains helper-only; `plugins: [libr2.so]`, admitted
  `w4nl64`, `iq8r`, `iq2_xxs`. The first two require compatible rotated/scale quantiser and
  expert GEMM, not just a matching operation name. The IQ2 route uses
  `r4d_ds41_ggml.hip` plus `r4d_ggml_wmma.hip` for
  `moe_gemm_ggml_qk256_gemv/tiled` with `type=iq2_xxs`.
- gfx1030 tail/head placement appears in `flashnext-4gpu`, `flashnext-4gpu-bf16i8`,
  `flashnext-2xtx-rdna2-tail`, `flashnext-2xtx-rdna2-tail-combine`,
  `flashnext-tp2xtx`, and `flashnext-2xtx-rdna2-head` configs. The target
  DeepSeek IQ2 tail-helper route is a **retention requirement**, not proof that current
  DeepSeek runs were captured with this binary. No live selection/issue evidence was gathered.
- The pinned upstream `libr2d/r2d_rows.cpp` contains native BF16 MoE GEMM/gather/scatter,
  routing, INT8-group Hadamard preparation and BF16/logits families, but **no**
  `moe_gemm_q` (W4NL64/IQ8R) or `moe_gemm_ggml` (IQ2-XXS). Native `libr2d`
  exports `rad_plugin_uses_generic()=1`, while upstream `libgeneric` supplies the
  hardware-neutral families separately; no claim of parity is made here.
- Existing `libr2d-bc` owns one rotated FP8 activation quantiser,
  not the quantised/ggml expert GEMM rows. In D2-3, retain only empirically needed rows,
  including a complete IQ2 layout/relayout and scratch/launch chain.

## Rewriter census and explicit exits (do not implement in D2-1)

Exactly **68 physical active rewrite-input lines** remain in `libr2`: `rewrites.txt`
(7), `native/r4d_moe.hip.rw` (38), `native/r4d_ds41_ggml.hip.rw` (23).
Comments and search-context lines are included in those 68; the actual mutation rules
are **one textual substitution plus three .rw hunks** (one MoE, two GGML).

| Source rule | Effect / affected rows | Chosen D2-3/D2-4 exit |
|---|---|---|
| `rewrites.txt` (1 substitution) | gfx12 `s_wait_storecnt` to gfx10.3 `s_waitcnt_vscnt`, in the pinned `r4d_fused_quant.hip` | Upstream architecture-specific store-drain seam, or a BC-owned native unit including pinned upstream unchanged with correct wait; preserve memory ordering. |
| `native/r4d_moe.hip.rw` (1 hunk) | Removes W4 integer launches and instantiates mandatory signed INT8 MoE launches behind gfx1030 guard | Own only the necessary native INT8/W4 rows with a BC unit that includes upstream unchanged; prove row/operand parity before retiring the replacement body. |
| `native/r4d_ds41_ggml.hip.rw` (prefetch hunk) | Replaces unsupported scalar prefetch with a no-op lambda | Upstream architecture-guard seam or owned native inclusion with a gfx1030 compile-time prefetch policy. Retain GGML IQ2 decoding. |
| `native/r4d_ds41_ggml.hip.rw` (BF16 dot hunk) | Replaces unavailable packed BF16 dot with two explicit `fmaf` products | BC-owned native inclusion or upstream arithmetic seam, with bit/quality qualification for IQ2-XXS and the complete relayout chain. |

The zero-rewrite target is therefore **68 to 0 physical lines** and **four to zero active
mutations**, after reverified ownership/selection in D2-3/4. No old library or
source rewrite is removed in D2-1, and no compatibility reader or alias is added.

## D2-1 stop gate: generic auto-inclusion is not inert

**Do not register or release the new generic plugin yet.** In pinned Radiance
`core/plugin/loader.cpp` (`Registry::load_dirs`, lines 873–1010), a nonempty
`--kernels` list excludes *ordinary* unnamed kernels, but if any named kernel
exports `rad_plugin_uses_generic()=1` it automatically **keeps all staged
unnamed generic kernel plugins** exporting `rad_plugin_generic()=1`. This
is an exception to the exclusive hierarchy, not a mere scan of unused names.
The loader also calls `stage_`/`dlopen` on all files before excluding
unnamed non-generic ones. The native `libr4d` exports
`rad_plugin_uses_generic()=1` (`libr4d/r4d_rows.cpp`); `libr3d-bc`
also exports this marker. Shipped serving configs name at least one of these
providers; none would name the new generic explicitly.

Therefore packaging `libgeneric_gfx1030.so` in
`radiance_home/kernels/` **could change already-shipped runtime selection,
startup, option/schema admission or fallback behavior** on gfx11/gfx12,
despite not appearing in any config. That fails D2-1's required
zero-shipped-behavior-change proof. Do **not** infer safety from the absence
of the plugin name in `archs.yaml` or YAML `server.kernels`.

For build feasibility only, standalone unmodified pinned-upstream
`libr2d` was configured and compiled for gfx1030, 22/22 Ninja steps,
producing `libr2d.so` in 63.1 seconds. Using the existing generic
component builder against unchanged upstream `libgeneric/` produced a
separately named `libgeneric_gfx1030.so`, 65/65 Ninja steps, 64.7 seconds.
Both .so files contain gfx1030 HIP offload bundles, and the native
`libr2d.so` exports 34 rows. This is **compile evidence only**, never
a selection, card or safe-release receipt.

The attempted component/CI/engine registrations were **reverted** after
the loader finding. Only this D2-0 evidence file is retained uncommitted;
`libr2`, `libr2_generic`, source rewrites, shipped configs and production
component membership remain unchanged. No new release bundle contains
these experimental outputs.

Unblock D2-1 only with an upstream-native, architecture-correct generic
selection contract that demonstrably excludes the gfx1030 provider on
unrelated existing configurations (including plugin staging and schema
registration), or a proven inert release location with deliberate activation
later. Avoid fallback aliases, compatibility readers and source rewrites.
Rerun the component/coupling/composition/release tests, lint and card-free
gfx1030 builds after that design is resolved.

## Open gates

Measured selected **and issued** rows at small/prequeued/large M, stored layouts
(including relayout bytes/alignment and scale dtype), scratch/launch chains, refusal
paths, decode throughput and parity for W4NL64/IQ8R/IQ2-XXS remain card-gated.
Classify unselected rows as droppable only after those complete receipts.
