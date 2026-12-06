# RUM26: the block-FP8 expert-weight path leaves the remote-MoE helper

The helper served three formats on its own kernels: W4NL64, block-scaled E4M3 (`fp8_e4m3_block`) and, through radiance's
native expert block, IQ8R and IQ2. Nothing serves block-FP8 experts now (no layout lists the format; the Qwen 35B FP8 helper
runs are retired), so the format, its GEMV kernels and everything that served only them are deleted. W4NL64, IQ8R and IQ2
are unchanged.

## Removed

- Kernels (`moe_lane_gemm.h`, 539 to 189 lines): `lane_moe_gemv_wide`, `lane_moe_gemv_h2<R>`, `lane_moe_gemv_mr`, the FP8 body
  of `lane_moe_gemv` (its `FP8` template argument), `e4m3x2_to_h2`, `GemvLdsRows`, `kMrRows`, `kMrTile`.
- `gemv_geometry.h`: variants `GenericFp8`, `WideFp8`, `H2Fp8R1/R2/R4`, `MultiRowFp8R4`, `Gfx12Fp8R2`; the `fp8`, `multi_row`,
  `h2_rows` and `wide` preferences. Two variants remain (`GenericW4`, `W4H2`) and the test is rewritten over them.
- Helper class (`moe_remote_gpu.h`): the block-FP8 branch of `set_weight_format`, its plane sizing, layout, upload and scale
  table branches, the `moe_fp8_`, `quant_plain_`, `gated_plain_` rows and the `gemv_h2_`, `gemv_wide_`, `gemv_mr_` state.
- Host reference: `moe_fp8_ref.h`, `moe_fp8_ref_test.cpp` (test `r3_moe_fp8_ref_test`), `quant_plain_engine` and the FP8 arm of
  `compute_host_engine_quantized` (now the int8 reference only).
- Backend contract: `MOE_FMT_FP8_E4M3_BLOCK`, its sizing case and name; the expert description no longer classifies E4M3 planes.
- Manifest and settings: format `fp8_e4m3_block` (the `formats` list, `archs.yaml`, `radiance_layout.py`), and the fields
  `helper_common.gemv.wide`, `.h2`, `.mr` (`R3_MOE_WORKER_GEMV_WIDE`, `_H2`, `_MR`) with their inventory entries, profile
  leaves, `HelperSettings` members, and manifest example values. A manifest that still carries them is refused by the strict
  reader. The examples' provenance record for the emptied `helpers/1/settings` is gone; their format lists name `iq2_xxs`.

## Kept

- `had_quant_act_fp8` and `gated_had_quant_fp8` (the W4 path's rotated quantisers).
- `GemvLdsRows`-free `lane_moe_gemv<TOKEN>` (the W4 debug comparison) and `lane_moe_gemv_w4h2<TOKEN>`.

## Not removed, and why

`rad0046_retained_moe_rows` still adds the `moe_gemm_fp8a8` row, its layout, shape and tile-width helper to libr4d, and the
`had_quant_act_fp8` row. The helper no longer looks the GEMM row up, but the patch is `validated`: changing it invalidates its
stored evidence (gate G4) and needs requalifying on a card, in its own change. The `had_quant_act_fp8` half is also still the
only source of that row in libr4d until libr4d-bc is listed in a serving configuration.

## Checks

- Compiled device code of the surviving W4 kernels, old helper (slice 1 lane build) against this one, for gfx1030 and
  gfx1100: `lane_moe_gemv_w4h2<TOKEN>` is identical instruction for instruction (both `TOKEN`); `lane_moe_gemv<TOKEN>` is
  identical except one PC-relative literal that addresses the constant table (the removed kernels shifted it). Instruction
  counts are equal (317/356 and 355/394 for the generic kernels, 839/877 and 901/943 for W4H2).
- CMake 3.28.4 lane build, component tests (all targets), Python tests, patch-lint.
- No engine start and no card: the owner's instruction for this slice was no GPU. The helper's launch of the two kept kernels
  is unchanged; what changed is which kernels exist and the selection that never reaches the removed ones.
