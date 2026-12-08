# RCS29: libr3d-bc in a kernel list without libr3 (2026-12-08)

Method: engine `debug-graph` start of the `qwen27b-2xtx` config (IQ8R, two gfx1100 cards), build 28f986d6 of the pinned radiance. Control: `libbciqr,libr3,libref`. End state: `libbciqr,libr3d-bc,libref` from a kernels directory without `libr3.so`.

| Run | libr3d-bc | Result |
|---|---|---|
| control | | declares |
| end state | without `rad_plugin_uses_generic` | refused: 93 device bands per rank with no kernel (rope, cast, add, silu_mul, gather_rows, scatter_rows, quant_act_i8, sample_*) |
| end state | with the export | declares, no error line |

Why: the loader brings in a generic GPU library under a `--kernels` list only when a named library says it imports from one. libr3 did (it compiles upstream's row table); libr3d-bc has its own registry and did not, so `libr3_generic` was left out.

Selected device rows, end state against control: every band libr3 served is served by libr3d-bc, generic and libbciqr bands are unchanged. One substitution: the 6 IQ8R geometries at M >= 65 go from `gemm_iq8r_tiled` to `gemm_nt_q_iq8r_halo_tiled_bc` (upstream libr3d's tiled kernel, priority 71). Their weights are stored `r4d.i8h.w.frag64` in both runs, so the halo row and the M <= 64 rows read the same bytes. The control asks the selector 28 more questions (extra band boundaries from libr3 rows that were not moved).

Not shown: output or speed of the end-state list. That is the S13 rehearsal.
