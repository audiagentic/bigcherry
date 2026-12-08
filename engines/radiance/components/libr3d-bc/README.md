# libr3d-bc

## Summary

BigCherry's RDNA3 (gfx1100) IQ8R tiled and Hadamard FP8 activation override library. To preserve
decode performance, configure `server.kernels` in the order
`libr3d-bc`, `libr3`, then `libr3d` (if included). Upstream source
is compiled unchanged, except libr4d's int8 GEMM unit (below), which is built from a rewritten copy.

## Outcome

Two rows are **registered**: the existing `gemm_nt_q_iq8r_halo_tiled_bc` for
`M >= 65`, and `had_quant_act_fp8_bc` for bf16, `group=128` and
`n % 128 == 0`. The latter launches the pristine upstream gfx11
single-group Hadamard kernel once per contiguous 128-element group, without
changing its arithmetic or introducing a DPP loop. **Registered does not
mean engine-qualified**: byte equality against rad0046 at model widths and
engine/helper resolution still need a gfx1100 card.

Also registered (RCS29): `hc_read_e4m3_bc`, `logits_gemm_i8_bc` (upstream's int8 head row), and eight
`gemm_i8a8_*_bc` / `gemm_iq8r_*_bc` rows over libr4d's `r4d_gemm_i8a8` unit with libr4d's own layout hooks
(`i8a8_rows.cpp`, `i8a8.hip` generated in the build). That unit is built from a copy of libr4d made by
`engines/radiance/rewrite/r3_rewrite.py` with the block rules in `native/` (12 statement-level blocks in the unit, 2 in the
prefill header it includes) through the standalone shim `bc_gfx11_compat.h` + `bc_gfx11_i8.h`; its device code is
byte-identical to libr3's. The same rules still sit in libr3, which keeps serving the shipped configs until the cutover;
`test_i8a8_unit_in_libr3d_bc.py` keeps the two copies equal.

`gemm_fp8a8_nt_m16_bc` / `gemm_fp8a8_tiled_bc` serve libr4d's `r4d_gemm_fp8a8` unit (`fp8a8_rows.cpp`, `fp8a8.hip` generated in the build)
with libr4d's text unchanged: no rewrite block, only the shim (`bc_gfx11_fp8.h` widens E4M3 codes to bf16 for the bf16 WMMA). Its device
code is byte-identical to libr3's build of the same unit.

`attn_{prefill,decode,decode_gq}_h256_gqa12_fp8kv_bc` (`attn_gqa12_rows.cpp`) serve libr4d's `r4d_attn_paged_h256_gqa12` unit (`units/attn12.hip`) unchanged through the shim: Flash-Next's page-4 E4M3 cache rows (RCS29 S08e).

`attn_vit_h72_bf16_bc`, `quant_act_i8g_bc`, `had_quant_act_i8g_bc` and `had_quant_act_iq8r_bc` (`quant_vit_rows.cpp`) serve libr4d's `r4d_attn_vit_h72_bf16` and `r4d_quant_act_fp8` units (`units/vit.hip`, `units/quant_act.hip`) unchanged through the shim (RCS29 S08e part 2).

`moe_gemm_iqr_bc` / `moe_gemm_iqr_mod4_bc` serve libr4d's `r4d_moe_iqr` unit unchanged (`moe_iqr_rows.cpp`, `moe_iqr.hip`). The unit calls
four run-map helpers that libr4d defines inside its MoE unit `r4d_moe.hip`, which is built here too (`units/moe.hip`).

`moe_gemm_w4a8i8_bc` / `moe_gemm_w4a8i8_mod4_bc` (`moe_w4i8_rows.cpp`) are the int8-activation rows of that unit (dtype `w4nl64a8i8h` is what
Flash-Next's routed experts use). The unit is libr4d's text with libr3's rewrite (`native/r4d_moe.hip.rw`): the native E4M3 W4 form the gfx1100 MoE
helper serves, chosen per launch from the helper or engine settings (`r3_moe_settings.h`), and the allocation extent of the activation tile in shared
memory, sized for halves (removing it makes Flash-Next's gate_up projections 1.8 to 2.5 percent slower, `docs/evidence/2026-12-07-rcs29-moe-w4i8-ab`).
The form's helper functions are `shim/bc_moe_native.h`. `moe_gemm_w4a8_bc` and `gated_had_quant_fp8_bc` (`moe_helper_rows.cpp`) are the rows that helper
selects (`docs/evidence/2026-12-08-rcs29-helper-rows`); the library exports its two form pins and configuration functions.
`r4d_cfg_gemm` (libr4d defines it in the row table, not built here) is `r4d_cfg.cpp`. Exit: RUM42 steps 1 and 5.

`gemm_mxfp4a8_{decode,gemv,tiled}_bc`, `quant_act_fp8_bc` and `rmsnorm_had_quant_i8g_bc` (`wfmt_rows.cpp`) are what the 27B TP3 q4bc, q6 and q6bc
configurations select beyond the int8 rows (`docs/evidence/2026-12-08-rcs29-wfmt-rows`). The three MXFP4 units carry libr3's native gfx11 loops (`native/*.rw`,
`shim/bc_mxfp4_native.h`); the decode row ends at 16 rows as in libr3 (RAD47). Exit: RUM42 step 6.

The twelve `attn_prefill_h256_gqa6_*_bc` rows (`attn_prefill_rows.cpp`: int8, E4M3, the opt-in qk8/pv8 forms, k6/v4 layouts, bf16) are the paged-prefill attention rows of libr4d's unit
`r4d_attn_paged_h256_gqa6` (built in `units/attn.hip`), every cache layout. The unit is libr4d's text with rad0051's gfx11 native implementation
(`BC_LIBR3_NATIVE`, `O_R3NATIVE`, both defined in `shim/bc_attn_native.h`, owner rad0051; the r3_-named helpers those headers call are
`shim/bc_gfx11_attn.h`), plus the launch-site blocks of `native/r4d_attn_paged_h256_gqa6.hip.rw`: the native or the original instantiation is chosen
per launch from the `attn_native` serving setting (`bc_engine_settings_snapshot()`, the plugin's one accessor call). No owned launcher replaces them:
the choice is inside the static `prefill_launch` template, which also owns the geometry, the split count, `CHK()` and `prefill_combine()`. The E4M3 cache is read through `shim/bc_attn_fp8_f16.h`: libr4d's unchanged `r4d_dt16.h` plus an explicit specialisation of `fp8x8_to_16x4w<DT16<1>>`, the direct E4M3-to-f16 conversion of `bcg_e4m3_f16.h` (our copy of libr3's conversion until libr3 goes). Device code of all 123 kernels of the unit (prefill and decode) and the host code of every entry point match libr3's build of the same unit. `r4d_cfg_split` is `r4d_cfg.cpp`. Exit: RUM42 steps 2 and 3.


## Detail

The native `libr3d/r3dh_gemm_i8a8.hip` is included unchanged by
`launcher.hip`; native `libr3d/r3dh_i8_layout.cpp` is included unchanged by
`layout.cpp`. The row uses the native tiled launch, group-256 layout and
relayout hooks, stored-weight encoding checks, and launch behavior. All
constraints except the measured M threshold are inherited from upstream's
`halo_iq8r_tiled_constraints`: `dtype=i8a8h`, `group=256`, `K>=256`,
`K%256=0`, `N>=128`, `N%128=0`.

The `M >= 65` bound comes from **docs/evidence tile bench libr3 vs libr3d**:
the native tiled row outperforms libr3 for wide prefill, whereas native
libr3d IQ8R rows are slower for some M=2..16 and M=17..64 shapes. Radiance
resolves rows in M bands at plan time: our row is absent from the band
ending at 64, allowing the configured `libr3` fallback to serve it.
The higher native-relative row priority is deliberate, though cross-library
precedence is controlled by library order, not priority. Listing `libr3d`
ahead of `libr3` would still make upstream's unconstrained IQ8R row
win below M=65.

The only exported dynamic symbols are the standard `rad_plugin_*` and
`rad_kernel_*` ABI entry points. The upstream `r3dh_*` functions and
layout hooks are hidden by the link version script.

The Hadamard launcher includes `libr3d/r3d_had_quant.hip` unchanged.
Its output shapes come from the likewise unchanged `libr3d/r3d_shapes.cpp`.
Each kernel block sees exactly one 128-element group; the grid covers
`M * (n / 128)` such blocks and writes one E4M3 group and one f32 scale
per block. The original 128-wide unit continues to own the FWHT and E4M3
encoding.

## Remaining qualification (requires gfx1100)

Verify `M=64` goes to `libr3` and `M=65` goes to `libr3d-bc` with
the library order above. Compare IQ8R layout and numerical hashes against
the engine reference across representative N/K, split_n and TP ranks;
then validate cold/warm latency, throughput and mixed decode/prefill.
For `had_quant_act_fp8_bc`, compare E4M3 code bytes and scale bytes with the
rad0046 row at representative model widths, and verify the engine and
remote-MoE helper select the -bc row with ordered plugin loading.
Until then this row must not be reported as engine-qualified.

The sixteen `attn_*_h256_gqa8_bs4_*_bc` rows (`attn_gqa8_bs4_rows.cpp`: Qwen4's prefill, split-KV decode and the gated decode forms for the bf16, int8, rotated int4 and rotated int6 caches) are libr4d's unit `r4d_attn_paged_h256_gqa8_bs4` built in `units/attn8.hip` through the same shim headers, with no rewrite block (libr3 has none for it). `fuse.cpp` includes libr4d's `r4d_fuse.cpp` unchanged for the gated rows' replace plans; `tAttnSplit` is libr4d's one tunable, owned here and compared field by field. Concurrent 1 for all, chain 2 for the four plain decode rows (libr4d's `kChained`).

The twenty-eight `attn_*` rows of `attn_decode_rows.cpp` (RCS29 S08c) are the gqa-6 page-16 prefill/decode, the gqa-6/-4/-2 split-KV decode and tree decode, the windowed gqa-2 and gqa-8 decode and the gqa-2/gqa-8 query-row rows: libr4d's descriptors field for field, launchers defined by `units/attn.hip` and the four geometry units `units/attn_h128_gqa4.hip`, `attn_h128_gqa2w.hip`, `attn_h128_gqa8w.hip` and `attn_h256_gqa2.hip` (libr4d's text through the shim, no rewrite). `attn_tunables.h` holds libr4d's one tunable for both attention tables. Chain 2 for the 18 rows libr4d's kChained and the KV registry's BC_KV_CHAIN name.
