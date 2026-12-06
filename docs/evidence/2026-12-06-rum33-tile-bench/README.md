# libr3 against libr3d at the per-rank FFN widths (RUM33)

One RX 7900 XTX, Radiance 2.5.0, `rad-kbench -m <container> --op gemm_nt_q --max-tok 2048 --bench`, arms differing only in `--kernels` (`libr3:libref`
against `libr3d:libref`), device microseconds per call, real weight bytes. Each container is a 4-layer slice of the Qwen3.8-27B IQ8R checkpoint
with the FFN cut to one per-rank width (`shape_container.py`, converted by the production converter): 6656 and 4096, the TP3 split of 17408
(6656 + 6656 + 4096), hidden 5120. Shapes reached: 13312x5120, 5120x6656 (width 6656); 8192x5120, 5120x4096 (width 4096), plus the container's other
gemm_nt_q cases. Every checked case passed in both arms (288 and 270 cases, worst rel_l2 1.6e-4). 54 geometries are paired per width; the JSON files hold every pair.

## Result (libr3d total / libr3 total, summed over paired geometries; below 1 is libr3d faster)

| Token rows | width 6656 | width 4096 |
|---|---|---|
| 1 | 362 / 368 us (0.98) | 316 / 323 us (0.98) |
| 2-16 | 1536 / 1499 us (1.02) | 1334 / 1315 us (1.01) |
| 17-64 | 1498 / 1969 us (0.76 by sum; geomean 1.08) | 1267 / 1620 us (0.78 by sum; geomean 1.09) |
| 65-2048 | 12986 / 14866 us (0.87 by sum; geomean 0.67) | 11331 / 12918 us (0.88 by sum; geomean 0.68) |

Geomean is of the per-geometry ratio libr3d/libr3. At 65 rows and up libr3d is about a third faster by geomean (about 12% by sum, as the 2048-row cases,
about -9%, dominate the sum). At M = 1 the two are equal. At 2-64 rows it is mixed: libr3d is slower by 5-20% at several narrow cases (13312x5120 at 16 rows
1.17x; 5120x4096 at 64 rows 1.38x; 5120x6656 at 64 rows 1.32x) and much faster at others (13312x5120 and 8192x5120 at 64 rows 0.49-0.51x, where libr3's narrow
kernel is slower than its own tile at 65 rows).

## Decision input

libr3d wins clearly from 65 rows. Below that neither library wins everywhere, so a split by row count needs per-row bounds on `M`, not only a library order
(libr3d's own IQ8R pair is bounded that way: `gemm_nt_q_iq8r_halo_m16` takes M 1-64 and `gemm_nt_q_iq8r_halo_tiled` any M at a lower priority).
