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

The device code being identical and the host code unchanged, the output hashes the unit harness compares are the same by construction. The unit harness itself could not be run:
its selftest edit anchors no longer match the pinned Radiance selftest (`unit_harness.py overlay-build` stops at its first anchor, a state that predates this change).

New on gfx1100: libr4d-bc is listed ahead of libr3d-bc there, so its `had_quant_act_fp8_bc` serves where libr3d-bc's row did. The seven quantiser kernels of that row built for gfx1100 here
have the same disassembly as libr3d-bc's build of the same unit. The row's numeric check on a card (RUM46's host-oracle script, `--plugin libr4d-bc`) is left to the next window.
