# libr3d-bc

## Summary

BigCherry's RDNA3 (gfx1100) IQ8R tiled and Hadamard FP8 activation override library. To preserve
decode performance, configure `server.kernels` in the order
`libr3d-bc`, `libr3`, then `libr3d` (if included). Upstream source
is compiled unchanged, except libr4d's int8 GEMM unit (below), which is built from a rewritten copy.

It also builds the owned IQR GEMM rows (`bc_gemm_iqr_nt_m64`, `bc_gemm_iqr_gated`, `bc_gemm_iqr_tiled`) for gfx1100, from libr4d-bc's sources
(`../kernel-shared/iqr`; one table and one unit, built once per card).

## Outcome

`gemm_nt_q_iq8r_halo_tiled_bc` serves IQ8R GEMMs at `M >= 65` with libr3d's halo tile. `had_quant_act_fp8_bc` (bf16, `group=128`,
`n % 128 == 0`) is libr4d's entry from `r4d_quant_act_fp8.hip`, as in libr3: its scales leave the sqrt(128) of the unnormalised transform to the
stored weight scale. An earlier own launcher over libr3d's kernel divided it out a second time (docs/evidence/2026-12-08-rcs29-had-quant-fp8-scale).

Also registered (RCS29): `hc_read_e4m3_bc`, `logits_gemm_i8_bc` (upstream's int8 head row), and five
`gemm_i8a8_*_bc` / `gemm_iq8r_*_bc` rows over libr4d's `r4d_gemm_i8a8` unit with libr4d's own layout hooks
(`i8a8_rows.cpp`, `i8a8.hip` generated in the build). That unit is built from a copy of libr4d made by
`engines/radiance/rewrite/r3_rewrite.py` with the block rules in `native/` (12 statement-level blocks in the unit, 2 in the
prefill header it includes) through the standalone shim `bc_gfx11_compat.h` + `bc_gfx11_i8.h`; its device code is
byte-identical to libr3's. The same rules still sit in libr3, which keeps serving the shipped configs until the cutover;
`test_i8a8_unit_in_libr3d_bc.py` keeps the two copies equal.

`attn_{prefill,decode}_h256_gqa12_fp8kv_bc` (`attn_gqa12_rows.cpp`) serve libr4d's `r4d_attn_paged_h256_gqa12` unit (`units/attn12.hip`) unchanged through the shim: Flash-Next's page-4 E4M3 cache rows (RCS29 S08e). There is no gated form: `attn_paged_gate_quant` is undeclared on gfx11, so the graph runs upstream's `libr3d` attention, then `gate_quant_fp8` (a row of this library: `libr3d` has none).

`quant_act_i8g_bc` and `had_quant_act_i8g_bc` (`quant_vit_rows.cpp`) serve libr4d's `r4d_quant_act_fp8` unit (`units/quant_act.hip`) unchanged through the shim (RCS29 S08e part 2). The vision tower's `attn_vit_h72_bf16_bc` and the IQ8R quantiser `had_quant_act_iq8r_bc` are gone (RUM32 D3-2): stock libr3d serves both, no slower.

`moe_gemm_iqr_bc` serves libr4d's `r4d_moe_iqr` unit unchanged (`moe_iqr_rows.cpp`, `moe_iqr.hip`). The unit calls
four run-map helpers that libr4d defines inside its MoE unit `r4d_moe.hip`, which is built here too (`units/moe.hip`).

`moe_gemm_w4a8i8_bc` and `moe_gemm_i8a8_bc` (`moe_w4i8_rows.cpp`) are the int8-activation rows of that unit (dtype `w4nl64a8i8h` is what
Flash-Next's routed experts use). The unit is libr4d's text with libr3's rewrite (`native/r4d_moe.hip.rw`): the native E4M3 W4 form the gfx1100 MoE
helper serves, chosen per launch from the helper or engine settings (`r3_moe_settings.h`), and the allocation extent of the activation tile in shared
memory, sized for halves (removing it makes Flash-Next's gate_up projections 1.8 to 2.5 percent slower, `docs/evidence/2026-12-07-rcs29-moe-w4i8-ab`).
The form's helper functions are `shim/bc_moe_native.h`. `moe_gemm_w4a8_bc` and `gated_had_quant_fp8_bc` (`moe_helper_rows.cpp`) are the rows that helper
selects (`docs/evidence/2026-12-08-rcs29-helper-rows`); the library exports its two form pins and configuration functions.
`r4d_cfg_gemm` (libr4d defines it in the row table, not built here) is `r4d_cfg.cpp`. Exit: RUM42 steps 1 and 5.

`had_quant_act_fp8_bc` (`wfmt_rows.cpp`) is the Hadamard-rotated E4M3 quantiser the gfx1100 MoE helper selects (libr4d's descriptor, unit `r4d_quant_act_fp8`; `docs/evidence/2026-12-08-rcs29-wfmt-rows`). The MXFP4 GEMM rows, `quant_act_fp8_bc` and `rmsnorm_had_quant_i8g_bc` left with the 27B q4bc, q6 and q6bc configurations (RUM42; restore point: tag `archive/rum42-27b-mxfp4-configs-20261213`).

The five `attn_prefill_h256_gqa6_*_bc` rows (`attn_prefill_rows.cpp`: E4M3, the opt-in qk8/pv8 forms and bf16) are the paged-prefill attention rows of libr4d's unit
`r4d_attn_paged_h256_gqa6` (built in `units/attn.hip`). The unit is libr4d's text with rad0051's gfx11 native implementation
(`BC_LIBR3_NATIVE`, `O_R3NATIVE`, both defined in `shim/bc_attn_native.h`, owner rad0051; the r3_-named helpers those headers call are
`shim/bc_gfx11_attn.h`), plus the launch-site blocks of `native/r4d_attn_paged_h256_gqa6.hip.rw`: the native or the original instantiation is chosen
per launch from the `attn_native` serving setting (`bc_engine_settings_snapshot()`, the plugin's one accessor call). No owned launcher replaces them:
the choice is inside the static `prefill_launch` template, which also owns the geometry, the split count, `CHK()` and `prefill_combine()`. The E4M3 cache is read through `shim/bc_attn_fp8_f16.h`: libr4d's unchanged `r4d_dt16.h` plus an explicit specialisation of `fp8x8_to_16x4w<DT16<1>>`, the direct E4M3-to-f16 conversion of `bcg_e4m3_f16.h` (our copy of libr3's conversion until libr3 goes). Device code of all 123 kernels of the unit (prefill and decode) and the host code of every entry point match libr3's build of the same unit. `r4d_cfg_split` is `r4d_cfg.cpp`. Exit: RUM42 steps 2 and 3.


## Detail

The native `libr3d/r3dh_gemm_i8a8.hip` is included unchanged by
`launcher.hip`; upstream `libhalo/halo_fp8_layout.cpp` (the `halo_rad_*_i8_block` hooks the native rows name) is included unchanged by
`layout.cpp`. The row uses the native tiled launch, libr4d's group-256 layout and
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

The operand shapes come from the unchanged `libr3d/r3d_shapes.cpp` and libr4d's `r4d_shapes.cpp`.

## Remaining qualification (requires gfx1100)

Verify `M=64` goes to `libr3` and `M=65` goes to `libr3d-bc` with
the library order above. Compare IQ8R layout and numerical hashes against
the engine reference across representative N/K, split_n and TP ranks;
then validate cold/warm latency, throughput and mixed decode/prefill.
Until then this row must not be reported as engine-qualified.

The three `attn_*_h256_gqa8_bs4_i8_bc` rows (`attn_gqa8_bs4_rows.cpp`) retain int8 prefill, decode and gated Hadamard decode. They compile libr4d’s unchanged gqa-8 unit through the shim; chain 2 applies only to plain decode.

The seven rows of `attn_decode_rows.cpp` retain gqa-6 page-16 prefill/decode, gqa-6 and gqa-4 E4M3 decode, gqa-6 and gqa-4 bf16 decode and windowed gqa-8 int8 decode. The shared scratch dispatcher still references all four geometry units, so their wrappers remain linked.

RUM32 D3-2b retires the rows no shipped graph or helper reaches; see `docs/design/radiance-libr3-row-disposition.md` for the exact list and restore point.

## Owned W4 Gemv row (RUM26 S3c)

`moe_gemm_w4a8_gemv_bc` (`w4_gemv_row.hip`) is the owned W4NL64 Gemv row for gfx1100, selected ahead of `moe_gemm_w4a8_bc` (priority one above). Inside the card's measured
band of M (`moe-remote/w4_gemv_bands.h`, derived from the recorded harness table `gfx1100.table` by `tools/lab/radiance/w4_gemv_bands.py`: GU and DN M 1-32, where the Gemv
beat the stock row, which is 3.7-6.5x slower at M <= 24) it runs the streaming Gemv kernel of `moe-remote/moe_w4_gemv_rows.h`; every other M, class or operand form launches
`moe_gemm_w4a8_bc`. The launch is shared with libr2d-bc and libr4d-bc (`libr2d-bc/r2_w4_gemv_launch.h`).
The row declares no ceiling on M, on purpose: the remote-MoE helper selects its `moe_gemm_q` row once, at its row capacity, and launches it at
every row count, so the band is chosen inside `launch` (the same in libr4d-bc).
