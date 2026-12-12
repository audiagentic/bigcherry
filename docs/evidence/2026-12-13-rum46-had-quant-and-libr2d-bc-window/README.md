# RUM46 step 3 and RUM32 D2-3 first gfx1030 comparison (card window, 2026-12-13)

Plugins built from main as of the window: libr3d-bc, libr4d-bc and libr2d-bc in a copy of the installed `<work-root>` build's radiance_home, one card of each architecture.

## RUM46: had_quant_act_fp8 against a host oracle (`tools/tests/release/had_quant_fp8_numeric.py`)

Six shapes (M 1 to 130, n 128 to 5120, group 128; zero, outlier, tiny, tie and alternating-sign groups), codes and f32 scales compared bit for bit with the
host oracle (libref has no row for this op): libr3d-bc on gfx1100, libr4d-bc on gfx1201 and libr2d-bc on gfx1030 all PASS (`had-quant-*.log`). The same
check with every scale multiplied by 1.01 is caught (scale mismatches in every group, `had-quant-mutant-scale-1.01.log`). An earlier run in the same window
failed only because it asked libref for a row that does not exist.

## RUM32 D2-3: libr2d-bc's moe_gemm_q rows against libr2 on the RX 6900 XT (gfx1030)

One rad-kbench `--all-rows --bench` replay of both libraries over fixtures recorded from containers. Only the Qwen4 IQ8R container recorded `moe_gemm_q` cases
(the IQ4R-v4 one recorded none, the Flash-Next fp8/IQ4R-MoE one did not finish its recording in 1500 s, the Qwen3.6 IQ8R one added none in range), so one row pair
ran: `moe_gemm_i8a8` (libr2d-bc `moe_gemm_i8a8_bc` against libr2 `moe_gemm_i8a8`): verdict and rel_l2 equal, device time ratio libr2d-bc/libr2 0.976
(`libr2d-bc-vs-libr2-pairs.txt`). Not covered: `moe_gemm_w4a8`, `moe_gemm_fp8a8`, `moe_gemm_w4a8_rows_bc`, and the two mod4 forms, which need fixtures with those dtypes.
