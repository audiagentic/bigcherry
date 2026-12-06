# libr4d-bc

BigCherry's RDNA4 override library, listed ahead of `libr4d` in `--kernels`; Radiance's own library serves every other
row (RUM32). Upstream source is read from the Radiance tree the component is built against and is never copied or
rewritten.

## Rows

- `had_quant_act_fp8_bc` (`had_quant_act_fp8`): the rotated FP8 activation quantiser at any multiple of 128. The unit
  includes `libr4d/r4d_quant_act_fp8.hip` and calls its file-local launcher with rotation on; the operand shapes are
  upstream's `libr4d/r4d_shapes.cpp`, compiled in. Everything but the plugin ABI is hidden.

Not yet shown: that a live engine selects the row, and that its output bytes equal today's patched `libr4d` row. No
serving config lists the library yet.
