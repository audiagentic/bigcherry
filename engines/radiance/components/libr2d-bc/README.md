# libr2d-bc

## Summary

BigCherry's RDNA2 library for gfx1030, listed ahead of `libr2` in a helper's libraries (RUM32): the rotated FP8 activation quantiser
(`had_quant_act_fp8`, libr4d-bc's row built for the other card) and the routed-expert GEMM rows `moe_gemm_{w4a8,w4a8_mod4,fp8a8,i8a8,i8a8_mod4}_bc`
(`extra_rows.cpp`; libr4d's descriptors, unit `r4d_moe.hip` read from the Radiance tree unchanged and compiled through the compatibility header with
the owned int8 tile `r2_i8_tile.h`), and the owned many-row W4 row `moe_gemm_w4a8_rows_bc` (`r2_w4_rows.hip`). No unit is copied or rewritten.

## Outcome

Built, not yet shown on a card (the stored-byte and timing comparison against libr2 is the one scripted gfx1030 window of RUM32 D2-3). It replaces the rows libr2 serves today for these ops; libr2 still serves the rest until D2-4.

## Detail

gfx10.3 lacks the FP8 conversion instructions the unit calls; `r3_compat.h` (libr3's, the layer libr2 builds every unit
through) supplies them, and the compiler includes it ahead of the unit (`-include`), so the unit is not edited or copied.
Settings and coupling are in [component.toml](component.toml).
