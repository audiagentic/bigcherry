# Flash-Next prefill after 2050.0.0: bisect across installed releases (2026-12-06 AEDT)

## Why

One `flashnext-parity.sh measure` launch of bc-radiance-2050.6.0 against the stored 2050.0.0 anchor read document prefill
-4.8%, long-7 -8.5% and long-8 -5.9% (decode level). That launch ran straight after a lane build and its 8-session and
long-7 decode rows were far off (the script's header calls both bimodal), so it was repeated as a same-session A/B.

## Method

2050.0.0, 2050.2.0, 2050.3.0 and 2050.6.0 each installed by `bc-release` into its own isolated root; one bc-serve start per
arm on the release's own `flashnext-4gpu` config, all four cards, order 0, 2, 3, 6, 0, 6. Per arm: one temperature-0
completion (text hash), then the `prefill-doc-44k` and `cold-27k-ttft` workloads.

## Result

| arm | document prefill tok/s | cold 27k TTFT s |
|---|---|---|
| 2050.0.0 (1st) | 3667.4 | 10.174 |
| 2050.2.0 | 3677.3 | 10.396 |
| 2050.3.0 | 3693.6 | 10.268 |
| 2050.6.0 (1st) | 3693.4 | 10.320 |
| 2050.0.0 (2nd) | 3668.6 | 10.109 |
| 2050.6.0 (2nd) | 3691.7 | 10.395 |

All six arms returned the same 343-character text (one hash). Means of the two runs: 2050.0.0 3668.0 tok/s and 10.14 s;
2050.6.0 3692.6 tok/s (+0.7%) and 10.36 s (+2.1%).

- Document prefill did not drop; the parity launch's -4.8% was a disturbed single launch.
- Cold TTFT is about 2% higher from 2050.2.0 on and stays there. The anchor's spread is 0.44% (two launches), and this is
  one workload with two runs at each end, so it is recorded as an unattributed drift of that size, not a regression with a
  cause.

## What changed between 2050.0.0 and 2050.2.0 in the helper's prefill path, checked card-free

- #2276 (the libr2 many-row W4 form as a registry row): `../2026-12-06-rum26-w4-row/` shows identical device code
  (VGPR/SGPR/LDS/spill counts and instructions), equal replay hashes at 64 to 2048 rows, kernel time within about 1% of the
  private form, and a same-session Flash-Next A B A B with cold TTFT +0.6% and prefill level or better.
- #2280 (block-FP8 expert path deleted): `../2026-12-06-rum26-fp8-deletion/` shows the surviving W4 kernels
  instruction-for-instruction equal on gfx1030 and gfx1100.
- #2285 (helper selects W4 rows through the registry), read from the helper logs of the parity launch: the gfx1030 helper
  picks `moe_gemm_w4a8_rows` and the gfx1100 helpers pick `moe_gemm_w4a8`, the rows the old name lookup chose (only libr2
  declares a `_rows` form). Selection is made once, at the protocol's largest row count.

No row is slower at prefill row counts in these records, so no fix follows from them.
