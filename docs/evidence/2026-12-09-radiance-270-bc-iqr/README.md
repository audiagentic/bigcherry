# bc-iqr GEMM unit at Radiance 2.7.0

Upstream 2.7.0 (d6be929d) changes `libr4d/r4d_gemm_iqr.hip` in its host launchers only: the operand structs are
zero-initialised and the gated entry reads the row's `chain` parameter. `bc_iqr_gemm.hip` takes the same lines (the owned
copy had the same uninitialised reads). No kernel text changes.

Check, without a card: `libbciqr` built from the composed 2.7.0 source with the owned unit before and after that merge.

| arch | kernels | device code differing | resource records changed / added / removed |
|---|---|---|---|
| gfx1100 | 3204 | 0 | 0 / 0 / 0 |
| gfx1201 | 3204 | 0 | 0 / 0 / 0 |

Not covered here: output hashes from the unit harness. `tools/lab/radiance/unit_harness.py` edits upstream's selftest by
text anchor, and 2.7.0 rewrote that selftest, so the harness needs its own port. The host launchers are exercised by the
pin bump's model runs (27B KLD and speed on the new build).
