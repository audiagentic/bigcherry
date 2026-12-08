# RCS29 S13: the gfx1100 MoE helper surface in libr3d-bc

## What a gfx1100 helper asks of its card library

Recorded 2026-12-08 on the installed release bc-radiance 2060.0.8: one served start of `flashnext-2xtx` (two gfx1100 helpers, no combine) and one of
`flashnext-4gpu` (the same two plus an RDNA2 tail, combine on). The seven shipped configs with gfx1100 helpers differ for those helpers only in `combine`.
Whole-machine `gpu` lease; the helpers' own logs and the dynamic loader's file log (`LD_DEBUG=files`).

| Asked of `libr3.so` | Answer |
|---|---|
| rows selected | `moe_gemm_w4a8` (gate_up and down), `had_quant_act_fp8`, `gated_had_quant_fp8`, `moe_gather_bf16` (the same on both starts) |
| pins called | `r4d_moe_gemm_pin_down_tile` (`R3_MOE_WORKER_MOE_DOWN_TILE=1 applied`); `r4d_moe_gemm_pin_prefill` only when a form is pinned |
| configuration | `bc_r4d_configure_helper` / `bc_r4d_helper_config` |
| libraries loaded | `libr3.so` alone: no `_generic` build is looked up on the W4 path |

`_generic` is upstream's libgeneric under another plugin name (`libgeneric-gfx11/bc_generic.cmake`). Only the helper's IQ2 and IQ8R weight formats load
it, and no shipped config runs those on gfx1100, so libr3d-bc gets no `_generic` of its own here.

## What moves

- Rows `moe_gemm_w4a8_bc` and `gated_had_quant_fp8_bc` (`moe_helper_rows.cpp`). The other two were already libr3d-bc rows.
- The two MoE form pins, exported.
- libr3's whole rewrite of the grouped MoE unit (`native/r4d_moe.hip.rw`: the native E4M3 W4 form) and `r3_moe_settings.h`, with the helper functions that
  form calls in `shim/bc_moe_native.h` (libr3's text). Residues, exit RUM42.

## Checks

See the pull request: per-symbol compare of the unit against libr3's and against the previous libr3d-bc build; the installed settings selecting the
dispatched form as libr3 does (`test_moe_helper_rows_in_libr3d_bc.py`, device-free).
