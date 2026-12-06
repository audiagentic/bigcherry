# hc_read_e4m3_bc on gfx1100 (RUM39), 2026-12-07

`rad-kbench` (bump-2.5.0 build), one 7900 XTX, Qwen4 IQ4R container, `--bench`, `--op hc_read`. Arms: `libbciqr:libr3:libr3_generic:libref`
(base) and `libr3d-bc:libbciqr:libr3:libr3_generic:libref` (the new row first). libr3d-bc built against the radiance source tree of the
installed 2.5.0 engine with `<work-root>` toolchains; the table is in `docs/planning/active/patching-radiance-upstream/RUM39.md`
("Measured"). 30 of 30 correctness cases pass (worst rel_l2 1.277e-2).

Result (device us per call, inject=1, rows 1/2/4/8): libr3 48.2/52.5/60.8/43.2, `hc_read_e4m3_bc` 20.2/23.9/29.2/38.7, gfx1201 libr4d 18.0/18.7/19.7/31.3. Full table in RUM39.

Built code object (card-free): `hc_up_w_kernel` 226 VGPRs with no spill (libr3: 256 and 66 dwords spilled; gfx1201: 100); `hc_read_g_down_kernel` 158, no spill. The first version of the row
(register cap only) removed the fused and A kernels' spills but gained 17 to 22% at 1 to 2 rows only: Qwen4's decode runs the G pair, not those.

Not measured here: engine decode. The gain at 1 to 4 rows is 28 to 31 us a call, about 80 calls a step.
