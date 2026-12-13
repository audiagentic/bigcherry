# RUM42 step 7: the IQR overlay folded into libr4d-bc (card-free proof, 2026-12-13)

libr4d-bc now carries the five IQR rows (embedding gather, vocabulary head, the three IQR GEMM rows) beside its quantiser row, built for gfx1100 and gfx1201 in one plugin;
the separate overlay plugin is gone. Built from this branch against the pinned Radiance source and compared with the overlay library of the installed release
(`<work-root>/installed-radiance/releases/<release>/radiance_home/kernels/`), per architecture:

| check | gfx1100 | gfx1201 |
|---|---|---|
| IQR kernels in the old library | 3204 | 3204 |
| of those, present in libr4d-bc | 3204 | 3204 |
| of those, identical disassembly (kernel by kernel, addresses dropped) | 3204 | 3204 |
| resource records (registers, LDS, scratch) changed | 0 | 0 |
| kernels only in libr4d-bc | 20 (the quantiser unit) | 20 (the quantiser unit) |

Row table: the five IQR rows keep their names, op, priorities (60, 70, 90, 80, 70), constraints, layout, relayout, scratch, unrelayout and fusion hooks; the table of the old library and
rows 1 to 5 of libr4d-bc are field-for-field equal (`tools/tests/release/test_libr4d_bc_iqr_rows.py` reads both). Row 0 stays `had_quant_act_fp8_bc`; no IQR row is in the registry
libr2d-bc shares. Exports: the version script is the overlay's own (`rad_*`, `bc_*`, the keyed-cleanup `rad_plugin_freed` among them); the only new dynamic symbols are
`rad_kernel_chain`, `rad_kernel_collective` (registry.cpp's) and one quantiser template instance.

What this shows, and what it does not: the device code of the five IQR rows is the same instruction for instruction on both architectures, and the row tables, hooks, concurrency
and chain answers equal the previous overlay's (`tools/tests/release/test_libr4d_bc_iqr_rows.py::PreviousOverlayTests`, run with `BC_PREVIOUS_OVERLAY_SO` naming the
previous release's overlay file and `BC_REQUIRE_BUILT=1`, which fails instead of skipping when an input is missing). Output hashes were NOT compared: the unit harness's
`overlay-build` stops at its first selftest edit anchor, because the pinned Radiance selftest has moved since the harness was written (a separate fix). The harness now takes
`--reference-overlay-plugin` so a renamed or folded overlay can be compared once the anchors are repaired.

gfx1100 quantiser row: libr4d-bc is listed ahead of libr3d-bc there, so its `had_quant_act_fp8_bc` serves where libr3d-bc's did. The row is built for gfx1100 from the same unit and
shim headers (seven kernels, disassembly identical to libr3d-bc's build). Scheduling now matches too: the row's concurrency answer is 1, libr3d-bc's value and libr4d's own. The
row has no scratch hook and keeps no state across launches (`r4d_quant_act_fp8_bc` only emits a kernel from its arguments), so concurrent launches are safe. This moves gfx1201 from
0 to 1 on purpose. libr2d-bc shares the registry and keeps 0. No numeric card run was made of the gfx1100 row.
