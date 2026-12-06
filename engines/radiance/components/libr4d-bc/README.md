# libr4d-bc

## Summary

BigCherry's RDNA4 override library, listed ahead of `libr4d` in `--kernels`; Radiance's own library serves every other
row (RUM32). Upstream source is read from the Radiance tree the component is built against and is never copied or
rewritten.

## Outcome

Built, not yet qualified: it has not been shown on a card that a live engine selects the row, or that its output bytes
equal today's patched `libr4d` row. No serving config lists the library yet.

## Detail

`had_quant_act_fp8_bc` (`had_quant_act_fp8`) is the rotated FP8 activation quantiser at any multiple of 128. The unit
includes `libr4d/r4d_quant_act_fp8.hip` and calls its file-local launcher with rotation on; the operand shapes are
upstream's `libr4d/r4d_shapes.cpp`, compiled in. Everything but the plugin ABI is hidden. Settings and coupling are in
[component.toml](component.toml).
