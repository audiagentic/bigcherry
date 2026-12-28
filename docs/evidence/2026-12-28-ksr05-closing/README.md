# KSR05: kernel libraries as they stand at the close (28 December 2026)

Radiance 2.13, main after #3966 and #3967. The library table is read from the built libraries, the rest from the tree.

## Libraries

Every library with device code has code for one card.

| Library | Cards | Rows | Size |
|---|---|---:|---:|
| glm | gfx1201 | 4 | 0.2 MiB |
| libavx | host | 382 | 13.6 MiB |
| libexchange | gfx1201 | 10 | 19.2 MiB |
| libexchange_gfx11 | gfx1100 | 10 | 18.9 MiB |
| libgeneric | gfx1201 | 350 | 16.3 MiB |
| libgeneric_gfx1030 | gfx1030 | 350 | 16.2 MiB |
| libgeneric_gfx11 | gfx1100 | 350 | 17.2 MiB |
| libr2d-bc | gfx1030 | 6 | 12.4 MiB |
| libr2d | gfx1030 | 41 | 8.0 MiB |
| libr3d-bc | gfx1100 | 78 | 130.4 MiB |
| libr3d | gfx1100 | 516 | 58.7 MiB |
| libr3moe | gfx1201 | 4 | 0.1 MiB |
| libr3moe_gfx11 | gfx1100 | 4 | 0.1 MiB |
| libr4d-bc | gfx1201 | 9 | 16.8 MiB |
| libr4d | gfx1201 | 678 | 223.2 MiB |
| libref | host | 382 | 4.3 MiB |
| spechub | gfx1201 | 8 | 0.5 MiB |
| spechub_gfx11 | gfx1100 | 8 | 1.1 MiB |

## Which kernel runs

Upstream's kernels are the default. Ours stay where upstream has none for the shape or where ours is faster over the sizes the
layouts launch, and the speed of the model must be no worse (owner, 28 December). `engines/radiance/reference/shadows.toml` lists
each row of ours that stands before an upstream row of the same name, with its reason. No row in it is without one.

@@STEP3@@

The two IQR rows on the R9700 (`bc_gemm_iqr_nt_m64`, `bc_gemm_iqr_tiled`) stay for quality. In the check of 22 December, with
Qwen4-35B-A3B IQ4R over 8,240 positions, upstream's kernels gave a mean KL of 0.03168 against 0.03135, and their mean loss in
likelihood was higher by 0.0063 nats, with every interval above zero.

GLM11 still judges the rows of other names (for example the int8 products of 65 rows and more) by the same rule.

## Connections the guard still allows

`tools/tests/release/test_kernel_library_boundaries.py` fails on a new connection between library folders. These remain:

| Kind | Places |
|---|---:|
| compatibility headers and rules (`shim/`) | 44 |
| upstream source files built or wrapped in our library | 19 |
| engine settings header | 5 |
| a file of another of our libraries | 1 |

The compatibility headers leave with GLM11. The upstream files are upstream's own units, built for our rows.

## Patches on library sources

| Patch | Stays because |
|---|---|
| rad0044 | route replay, in the diagnostic build only |
| rad0056 | mixed 16/8 cache readers that upstream units include |
| rad0107 | tighter bound in the fused recurrent update, 1,256 to 892 vector spills |
| rad0112, rad0116 | launch rules of the int8 products |
| rad0115 | launch thresholds of the expert product |
| rad0119 | the generic library stands before the card's own in the XTX list, so its sparse-attention scorer must decline |
| rad0126 | leaves with GLM11 |
| rad0127 | sparse attention reader for the mixed cache |

The five exchange patches (rad0017, rad0021, rad0024, rad0032, rad0033) left with KSR13, except the engine part of rad0017.

## Library order on the XTX

The generic library stays before the card's own. Upstream orders them the other way round. That order would change the row of 20 of
804 operations, and at 512 to 2,048 rows three of them are slower with the card's own kernel (device time, both orders agree):

| Operation at 2,048 rows | Generic, us | Card's own, us |
|---|---:|---:|
| `hc_enter`, Qwen4 | 37 | 91 |
| `hc_enter`, NemoChonk | 51 | 173 |
| `hc_write`, Qwen4 | 78 | 128 |
| `router_topk`, Qwen4 | 5.6 | 8.6 |

## Rows without a page that states their error

No evidence page names these rows together with an error or an exact match. A page may still cover one as part of a whole model
run. This is a list, not a finding that a row is wrong.

- libr2d-bc: `moe_gemm_w4a8_rows_bc`.
- libr3d-bc: `router_sigmoid_gemm_topk_scatter_top10_bc`, `relu2_clamped_quant_fp8_g32_bc`, `quant_act_fp8_g32_bc`, `gemm_i8a8_multi_m16_bc`, `attn_prefill_h256_gqa6_b16i8_bc`, `attn_decode_h256_gqa6_b16i8_bc`, `kv_store_page16_b16i8_bc`, `kv_store_page16_h128_b16i8_bc`, `router_gemm_topk_scatter_bf16_bc`, `gdn_recurrent_update_k128_v128_bf16_fp32state_bc`, `attn_prefill_h128_gqa8_b16i8_bc`, `attn_decode_h128_gqa8_b16i8_bc`, `attn_prefill_h128_gqa8w_b16i8_bc`, `attn_decode_h128_gqa8w_b16i8_bc`, `attn_decode_h128_gqa16_b16i8_bc`, `attn_prefill_h128_gqa16w_b16i8_bc`, `attn_decode_h128_gqa16w_b16i8_bc`, `attn_window_h128_gqa16_b16i8kv_bc`, `moe_gemm_w4a8_gemv_bc`, `attn_prefill_h256_gqa8_b16i8_bc`, `attn_decode_h256_gqa8_b16i8_bc`, `attn_decode_ghq_h256_gqa8_b16i8_bc`, `qkv_norm_rope_kv_store_h128_b16i8_bc`.
- libr4d-bc: `moe_gemm_w4a8_gemv_bc`, `qkv_norm_rope_kv_store_h128_b16i8_bc`, `attn_decode_h128_gqa16_b16i8_bc`, `attn_window_h128_gqa16_b16i8kv_bc`.
