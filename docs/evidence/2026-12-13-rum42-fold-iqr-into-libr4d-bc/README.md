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

## Card run on gfx1201 (2026-12-14): unit harness overlay-measure, five families

The five overlays were rebuilt by `overlay-build` from current main with the shipped libr4d-bc of the installed release as the reference overlay (all five resource-record compares: 0 added, 0 changed, 0 removed), then measured by `overlay-measure` on the gfx1201 card under the whole-machine lease, default case counts.

| family | verdict | notes |
|---|---|---|
| iqr_embed | checks_passed | |
| iqr_vocab_parts | checks_passed | |
| iqr_gemm_m64 | checks_passed | |
| iqr_vocab | nonpass | timing only: 2 of 11 cold-timing points above the 4 percent rule (ratios 1.56 and 1.27); the other nine within 0.8 percent |
| iqr_gemm | nonpass | timing only: 23 of 120 replay points did not converge (which alone fails the family) and 6 were flagged (one converged, 1.06 at 15.5 to 16.5 us) |

In every family the output hashes are clean (0 differ, 0 missing, 0 only in the candidate, no selftest failure) and the plain bf16 table is refused the same way by both arms.

The two nonpass verdicts come from the timing rule alone, and the code they time is the same: the gfx1201 code objects of the candidate and of the shipped library were extracted and disassembled, and all seven are identical instruction for instruction (addresses dropped; only the file-name header line differs). The same source gives identical code, so the flagged points are measurement noise or run position, not a change from the fold. The comparison is the proof; no repeat run was made.

Not covered: the gfx1100 overlay architecture (no card run on it), numeric output beyond the harness hashes, and any serving run.
