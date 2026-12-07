# hc_read_e4m3_bc on gfx1100 (RUM39), 2026-12-07

`rad-kbench` (bump-2.5.0 build), one 7900 XTX, Qwen4 IQ4R container, `--bench`, `--op hc_read`. Arms: `libbciqr:libr3:libr3_generic:libref`
(base) and `libr3d-bc:libbciqr:libr3:libr3_generic:libref` (the new row first). libr3d-bc built against the radiance source tree of the
installed 2.5.0 engine with `<work-root>` toolchains; the table is in `docs/planning/active/patching-radiance-upstream/RUM39.md`
("Measured"). 30 of 30 correctness cases pass (worst rel_l2 1.277e-2).

Result (device us per call, inject=1, rows 1/2/4/8): libr3 48.2/52.5/60.8/43.2, `hc_read_e4m3_bc` 20.2/23.9/29.2/38.7, gfx1201 libr4d 18.0/18.7/19.7/31.3. Full table in RUM39.

Built code object (card-free): `hc_up_w_kernel` 226 VGPRs with no spill (libr3: 256 and 66 dwords spilled; gfx1201: 100); `hc_read_g_down_kernel` 158, no spill. The first version of the row
(register cap only) removed the fused and A kernels' spills but gained 17 to 22% at 1 to 2 rows only: Qwen4's decode runs the G pair, not those.

Engine arm (stock 2050.7.0 radiance, scratch home holding the new libr3d-bc.so, one file of that name; `debug-graph` first showed `hc_read -> hc_read_e4m3_bc (libr3d-bc)`), two 7900 XTX, tp 2, Qwen4 IQ4R + DFlash2 depth 3, n-gram table in RAM, ABBA, two runs an arm:

| arm | 1 stream tok/s | 4 streams tok/s | step at 1 stream (ms) | `hc_read` us/call (profile-ops) |
|---|---|---|---|---|
| A, `libbciqr,libr3,libr3moe,libref` | 75.5, 75.4 | 228.9, 229.2 | 13.19, 13.20 | 70.5 |
| B, `libr3d-bc` first | 89.3, 89.2 | 236.4, 236.6 | 11.16, 11.17 | 52.8 |

-2.03 ms a decode step (-15%) is the result; the tok/s columns (+18% single stream, +3.3% at 4 streams) are this run's own pair only. Their absolute values are not comparable with the earlier tp2 table (174.7 tok/s, `docs/evidence/2026-12-07-qwen4-iq4r-single-card/`): that run accepted about 2.3 outputs a step, this A/B about 1.0, so the same step time gives a different tok/s. Compare steps, not tok/s, across the two. The canary completion has the same md5 in all six arms. kbench at larger rows (inject=1, libr3 -> row, us): 64 98.5 -> 93.0, 128 95.2 -> 89.8, 256 163.5 -> 150.8, 512 288.0 -> 289.0: no regression for prefill chunks. Rows other than n 2048, hc 4, inject 1 (the n 2560 fused form, `inject=0`) stay on libr3. The profile figure includes the whole read at real shapes; it is still 1.35 times the R9700's 39 us.

Not measured here: the previously open engine decode question (answered above). The gain at 1 to 4 rows is 28 to 31 us a call, about 80 calls a step.
