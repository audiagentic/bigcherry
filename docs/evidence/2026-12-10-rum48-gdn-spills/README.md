# RUM48: where the 2.7.0 gfx1100 gdn slowdown comes from (2026-12-10)

## Card-free bisect (resource usage, gfx1100, the libr3d-bc gdn recurrent unit, 248 kernels)

Same compiler flags as the build; vector-register spills summed over the unit's kernels:

| source | spill sum | max a kernel |
|---|---|---|
| 2.6.0 file | 960 | 22 |
| 2.7.0 file | 1256 | 36 |
| 2.6.0 + the flattened 1D grid only | 960 | 22 |
| 2.6.0 + the early bound/accepted-count hoist and runtime staging flag (no flatten) | 1256 | 36 |
| 2.7.0 without the anchor bound line | 892 | 21 |
| 2.7.0 with that line as wave-uniform scalar check (rad0107) | 956 | 22 |

The flattened grid, the `use_stg` flag and the CV bound cost nothing. The one line `if (ANC && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;` placed early keeps the accepted count and token count live and costs the spills. Moving it later, or `__builtin_expect`, did not help (1086, 1224). Checking it on `readfirstlane` copies (both values are the workgroup's sequence's, so wave-uniform) keeps the exact bound and gives the 2.6.0 count back.

## Hardware (Qwen4 over two 7900 XTX, dispatch stamps every 4th pass, ABBA, same 864-record decode tape, first two passes dropped)

| | pass span us (two launches) | gdn recurrent update us a call | ar_hc_write us a call |
|---|---|---|---|
| 2.6.0 (earlier run) | 9492, 9525 | | |
| 2.7.0 build | 9576, 9595 | 30.1, 30.4 | 42.0, 42.0 |
| 2.7.0 + rad0107 | 9554, 9510 | 27.7, 27.5 | 39.6, 39.0 |

The pass span is 0.56% shorter than the 2.7.0 build and within 0.3% of 2.6.0's mean (9508 us). The ar_hc_write row also fell, so part of the earlier +4% there follows the same cause (its chained neighbour's resource footprint) or run noise; hc_read_g_down and hc_up_w are unchanged (48.6 and 55.9 us against 47.5 to 49.7 and 54.1 to 57.8).

Token identity: the Qwen4 MTP layout is not run-to-run deterministic (two launches of the same build diverge by near-tie flips), so this canary cannot gate it; the change is a bound check with the same predicate on uniform values.
