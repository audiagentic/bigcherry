# hc_read on gfx1100 against gfx1201, Qwen4 IQ4R container (2026-12-07)

`rad-kbench` (bump-2.5.0 build, same plugin ABI as the installed libraries) on the Qwen4 IQ4R container, `--bench`, one 7900 XTX
(gfx1100, libr3) and one R9700 (gfx1201, libr4d), device microseconds for one call, cold weights. Kernel-level times on one
card each, not engine results. Geometry `n=2048 hc=4 lowrank=256 dtype=bf16 mix=e4m3 inject=1 group=128 rotate=1` (the rows the
engine's decode graph asks for):

| rows (M) | gfx1100 libr3 us | gfx1201 libr4d us | ratio |
|---|---|---|---|
| 1 | 48.0 | 18.0 | 2.67 |
| 2 | 53.1 | 18.7 | 2.85 |
| 4 | 60.7 | 19.7 | 3.09 |
| 8 | 42.7 | 31.3 | 1.37 |
| 16 | 47.1 | 32.8 | 1.44 |
| 32 | 53.8 | 37.3 | 1.44 |

The other variant (`inject=0 group=0 rotate=0`) shows the same shape (44.7, 49.5, 56.8, 38.5 us at 1, 2, 4, 8 rows on gfx1100;
15.4, 15.9, 18.3, 26.6 us on gfx1201). The engine measured 69 us a call on gfx1100 and 39 us on gfx1201 at the real decode
shapes with `profile-ops` on.

Other ops, same container, rows 1 to 16 (gfx1100 libr3 / gfx1201 libr4d, same geometry): `gemm_nt_q` (i8a8h shapes) is equal
or faster on gfx1100 (ratio 0.76 to 0.98 for K >= 2048 and N >= 2048, 1.1 to 1.2 for N <= 512); `logits_gemm` 0.74 to 0.82.
libr3d's `gemm_nt_q_i8a8_halo_m16` is 1.0 to 2.3 times libr3's depending on the shape (slower on N=2048 K=10240), so it is no
replacement for libr3's row. `hc_read` has a row only in libr3, libr4d and libref (no libr3d row).

Not measured: `moe_gemm_q` over the IQR experts. The container's trellis-coded expert planes make kbench stop with
"moe_gemm_iqr cannot lay out the table 'w' ... container format error" (40 cases), and the same container's IQR `gemm_nt_q`
cases are skipped. Whether libr3d's native gfx11 `moe_gemm_iqr` beats libr3's compat build is therefore open; it needs a kbench
build that reads the container (the v2.6.0 build lays it out) or an engine A/B with libr3d naming only that op.
