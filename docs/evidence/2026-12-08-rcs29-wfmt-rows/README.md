# RCS29 S13: the audit's last selected rows

## What the graph audit found

All 14 configurations that load libr3 were graphed (the engine's `/graph` export of a started build). Five rows those graphs select were marked dropped:
`gemm_mxfp4a8_decode`, `gemm_mxfp4a8_gemv`, `gemm_mxfp4a8_tiled`, `quant_act_fp8` (27B TP3 q4bc and q6) and `rmsnorm_had_quant_i8g` (also q6bc). The drop had
been made by reading formats, not graphs. The graphs are now `fixtures/shipped_graph_selections.json` and the two recorded helper starts (Flash-Next 2xtx and
4gpu) are `fixtures/shipped_helper_selections.json`; `test_libr3_selection_coverage.py` fails on a selected row that is dropped or uncovered. Not every
configuration with a gfx1100 helper had its helper recorded; the other five use the same helper binary and expert format.

## What moved

Rows `*_bc` in `wfmt_rows.cpp`; the three MXFP4 units with libr3's native loops and helper text; the decode row's gfx11 bound (RAD47).

## Checks

- Per-symbol device assembly against libr3's build: MXFP4 decode 321 of 321, gemv 35 of 35, tiled 14 of 14, the activation quantiser unit 21 of 21, the fused
  quantiser unit 287 of 287 identical.
- Owned table against libr4d's descriptors (with the one RAD47 bound), the tunable tables and launch-configuration readers against libr4d's and libr3's.
- Every band the 14 graphs select is covered by a built libr3d-bc row; the helper-asked rows are registered.
- Release suite with the built plugin: 725 OK (7 skipped).
- Served checks (text hash, per-prompt time) run in the S13 rehearsal on a q4bc or q6 configuration.
