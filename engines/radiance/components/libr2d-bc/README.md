# libr2d-bc

## Summary

BigCherry's RDNA2 override library: the rotated FP8 activation quantiser (`had_quant_act_fp8`) for gfx1030, listed ahead of
`libr2` in a helper's libraries (RUM32). It is libr4d-bc's row built for the other card: the sources are libr4d-bc's, and
the upstream unit is read from the Radiance tree unchanged.

## Outcome

Built, not yet shown on a card. It replaces the row libr2 gets today from the rad0046-patched libr4d row table.

## Detail

gfx10.3 lacks the FP8 conversion instructions the unit calls; `r3_compat.h` (libr3's, the layer libr2 builds every unit
through) supplies them, and the compiler includes it ahead of the unit (`-include`), so the unit is not edited or copied.
Settings and coupling are in [component.toml](component.toml).
