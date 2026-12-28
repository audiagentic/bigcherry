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
each row of ours that stands before an upstream row of the same name, with its reason. No row in it is unmeasured any more, except the three named below.

### The 14 rows on the XTX that had no measurement

Seven were timed on one RX 7900 XTX on 28 December, both libraries first in turn, the output held against the reference. The
timing had one case, one row wide, for six of them. The sizes 1 to 4,096 come from the
[measurement of 23 December](../2026-12-23-glm11-m0/README.md), made on Radiance 2.12 under the rows' earlier names. The points
both have agree within 6 %.

| Row | Ours against upstream | Decision |
|---|---|---|
| `gdp_gate_norm_had_quant_i8g_bc` | 1.05 to 1.84 times as fast, every size | keep |
| `wres_read_had_quant_i8g_bc` | 1.08 to 1.29 times as fast, every size | keep |
| `relu2_clamped_had_quant_i8g_bc` | level at small sizes, mostly 1.5 times and more from 256 rows | keep |
| `relu2_clamped_quant_fp8_g32_bc` | 0.4 us slower to 32 rows, up to 1.67 times as fast from 64 | keep from 64 rows |
| `quant_act_fp8_g32_bc` | 0.4 us slower to 128 rows, faster above except at 1,024 | keep from 256 rows |
| `moe_gemm_mxfp4a8_bc`, down product | 2 to 4 times as fast at 8 to 32 rows, else level | keep |
| the same row, up product | takes 5 times as long at 1 to 4 rows and twice at 8 to 64 | to upstream |
| `moe_gemm_w4a8_bc` | upstream has no row for the stored format of the helpers | keep |
| `moe_gemm_iqr_bc` | part of the IQR set below; only XTX helpers of IQ4R layouts load it | keep |
| `gate_quant_fp8_bc` | level to 256 rows, upstream 8 % faster at 2,048 and 4,096 | to upstream |
| `kv_store_fp8_bc`, `gate_had_quant_iq8r_bc` | no layout loads them | to upstream |
| `prefetch_bc`, `gemm_i8a8_multi_m16_bc`, `gdn_conv_recurrent_update_had_k128_v128_bf16_bc` | the test bench cannot replay them | to upstream if the served Qwen4 comparison is no slower |

NemoChonk runs the up product through the fused row `moe_mxfp4_relu2_fp8_bc` (29 us at one row), so the slow case above costs it
nothing today.

The deletions and the size limits are one change with GLM11's, in its pull request, so that each layout is compared once.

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

## Upstream units we still edit

Ten rule files in `libr3d-bc/native` change upstream's own units for the RX 7900 XTX when the library is configured:

| Unit | Change |
|---|---|
| `r4d_attn_paged_gqa8`, `r4d_attn_paged_h256_gqa6`, `r4d_attn_paged_window` | native matrix form of the prefill, and its launch |
| `r4d_moe` | native W4 form for the expert helpers |
| `r4d_gdp` | a barrier drain in the fused tail loop |
| `r4d_hc_bf16` | the down projection without vector spills |
| `r4d_gdn_recurrent_update_k128_v128_bf16_fp32state`, `r4d_model_bf16`, `r4d_q8.h`, `r4d_quant_act_fp8` | the card's own FP8 packer |

GLM11 removes a file when the last row built from it goes to upstream.

Two lab tools still name the old library `libr3`: `iq6r_v4_convert_experimental.py` is locked to release 1170.26.0 and
`native-mixed-ar` to Radiance 2.2, which both have a library of that name. They do not run on a current build.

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
