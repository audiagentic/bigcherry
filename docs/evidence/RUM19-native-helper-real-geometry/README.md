# Native W4NL64 helper at Flash-Next geometry: NOT READY

Native decode remains slower at real helper geometry, and strict BF16 equality
fails at several row counts. Both Runner enqueue sites remain unchanged.
No selector, managed patch, executor, format flag or compatibility path was added.

The model's `target-hf/config.json` declares hidden size2560, expert intermediate
size640, 512 experts and top-k10. Correction from the W4 continuation: bootstrap
`Relayout` counts are per projection, not per expert. Retained production receipts
`20261130T132233Z-486131` (helper0) and `20261130T132234Z-486131`
(helpers1/2) report428/460/136 calls, corresponding to214/230/68 experts.
Each projection pair occupies2,534,400 bytes; layer0 totals542,361,600 /
582,912,000 /172,339,200 confirm those counts. The sweeps below actually loaded
428/460/136 experts, twice the historical ownership. The measurements remain
valid fixture observations; production ownership qualification is withdrawn.
See [the continuation](../RUM19-w4-small-row-migration/README.md).

This is a one-layer actual Runner/native comparison with **synthetic weights,
activations and routes at real geometry**, not a real traffic replay or engine
start. The container has 512 experts; each run loads/declares twice its helper's
layer-0 count. All ten slots select owned experts, with expert index
`(token * 5 + slot) % owned_experts`. This is a controlled dense owned-route
case, not a claim about the distribution of production helper requests or
all layers. Rows are 1, 2, 4, 8, 32 and 512 on each card.

The harness borrows the actual Runner's loaded device views and uses the prior
candidate's Builder/Program/MoeQ/Ctx request path with `hr_in` rotated E4M3.
Native and Runner consume identical activation and scale bytes, weight pointers
and BF16 route weights. Source composition is `7b60e5f2177b0c7ad5c930824a48c6ec`;
this is the prior parity provider, not a claim about the lead's installed release.
The original CPU reference pass is skipped after the actual Runner/native output
comparison; it is not the equality oracle. Native code remains scratch-only.

## Unprofiled equality and timing

Times are host monotonic microseconds, medians of 32 alternating pairs with
completion waits. Native inputs are staged and its output delivery is excluded;
Runner includes its full enqueue and sync. This favors native. Runner uses the
production fused small front end, packed-f16 W4 GEMV and large-lane GEMV through
32 rows, with down tile 1. The same binary contains gfx1030 and gfx1100 targets.
Each XTX is measured independently with its own ownership count; this is not a
combined two-card latency or a full model measurement. Unequal cells count BF16
words with different bits, rather than a tolerance comparison.

6900 XT (gfx1030), 136 experts

| Rows | Unequal BF16 cells | Native us | Runner us | Ratio |
|---:|---:|---:|---:|---:|
| 1 | 218 | 1304.352 | 157.857 | 8.26 |
| 2 | 0 | 1815.754 | 199.740 | 9.09 |
| 4 | 3 | 2562.207 | 325.635 | 7.87 |
| 8 | 24 | 4376.094 | 573.491 | 7.63 |
| 32 | 5 | 18955.849 | 1640.229 | 11.56 |
| 512 | 0 | 39069.560 | 43718.967 | 0.89 |

XTX helper0 (gfx1100), 428 experts

| Rows | Unequal BF16 cells | Native us | Runner us | Ratio |
|---:|---:|---:|---:|---:|
| 1 | 0 | 303.094 | 135.339 | 2.24 |
| 2 | 0 | 473.818 | 214.624 | 2.21 |
| 4 | 70 | 595.695 | 266.720 | 2.23 |
| 8 | 0 | 808.540 | 370.953 | 2.18 |
| 32 | 804 | 1984.058 | 1111.401 | 1.79 |
| 512 | 0 | 2700.532 | 2967.966 | 0.91 |

XTX helper1 (gfx1100), 460 experts

| Rows | Unequal BF16 cells | Native us | Runner us | Ratio |
|---:|---:|---:|---:|---:|
| 1 | 0 | 304.135 | 137.627 | 2.21 |
| 2 | 0 | 479.030 | 218.405 | 2.19 |
| 4 | 70 | 598.972 | 273.584 | 2.19 |
| 8 | 0 | 789.559 | 367.148 | 2.15 |
| 32 | 804 | 2134.201 | 1148.610 | 1.86 |
| 512 | 0 | 3032.511 | 3252.414 | 0.93 |

Device event means, 6900 XT (gfx1030), 136 experts

| Rows | Scatter us | Up us | Quant us | Down us | Gather us |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.03 | 907.56 | 9.09 | 302.31 | 10.59 |
| 2 | 10.44 | 1341.75 | 9.22 | 390.41 | 10.88 |
| 4 | 10.44 | 1807.44 | 9.19 | 579.31 | 10.72 |
| 8 | 12.72 | 3172.34 | 10.09 | 951.38 | 10.34 |
| 32 | 19.09 | 12698.41 | 11.56 | 6024.41 | 17.75 |
| 512 | 28.91 | 26282.59 | 37.84 | 12153.34 | 48.84 |

Device event means, XTX helper0 (428 experts)

| Rows | Scatter us | Up us | Quant us | Down us | Gather us |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.66 | 154.19 | 13.84 | 143.44 | 12.88 |
| 2 | 13.84 | 186.94 | 14.94 | 216.62 | 15.62 |
| 4 | 12.59 | 255.25 | 16.0 | 296.12 | 14.59 |
| 8 | 11.25 | 380.28 | 19.34 | 436.28 | 12.34 |
| 32 | 10.59 | 711.75 | 11.69 | 1262.88 | 12.69 |
| 512 | 20.5 | 1708.41 | 34.09 | 922.81 | 49.12 |

## Attribution and remaining change

The stage tables use the existing native Ctx `profile_ops` / `dump_profile`
device-event pairs. The first request is excluded by subtracting its event totals
and calls from the final totals; each entry is the mean of 32 subsequent calls.
Printed millisecond totals limit reconstructed precision to approximately 0.03 us.
Profiled runs add synchronizations and are **not comparable** to the unprofiled
latency tables. `wait us` is separate and not folded into kernel times.
The trace attempt with rocprofv3 failed before native initialization: its runtime
provided no interrupt signals to the AQL backend. Its partial trace is not used.
The failed profiler process spun in its signal handler and was terminated by its
recorded PID; no other process was stopped.

At one row on gfx1030 the up/down operations consume about 1210 us of the
1240 us measured device work. On gfx1100 they consume about 298 us of 337 us.
At eight rows on gfx1030 they consume about 4124 us; scatter, quant and gather
together take about 33 us. This is primarily an arithmetic/kernel-path gap at
this geometry, not evidence that removing three launches alone will close it.

The scratch intermediate diagnostic at one row on gfx1030 finds identical sorted
indices, but 5 different bytes in the BF16 gate/up output, then 4 different gated
quant code bytes and 4 scale bytes, then 915 different down-output bytes. Thus the
first observed divergence is gate/up, before gated quantization or gather. This
localizes a numerical difference; it does not identify its exact rounding
instruction or establish which path is closer to a high-precision oracle.
At larger rows the sort order can differ, so direct intermediate byte counts
are not interpreted unless the sorted indices agree. Final output comparison
remains in token order and is valid independently of sorted order.

The existing native `moe_w4_rows_kernel<I8>` is explicitly restricted to `W4 == 1`:
it reads fragment-tiled code loads and BF16 scales per 128 K. W4NL64 (`W4 == 2`)
uses row nibble loads and E4M3 scales per 64 K, with the fixed scale factor.
Its signature has no W4 template parameter to select those different readers.
Widening that `if constexpr` alone would misread both planes. The native registry
has no declaration for the helper's private `lane_moe_gemv_w4h2` family.

The smallest remaining native change is to extend the existing native small-row
implementation with W4NL64-aware code/scale reads and accumulation that preserves
the Runner's BF16 results, then qualify both projections and the dynamic row
selector through a managed patch/component. One-row dispatch alone also cannot
fix the measured rows 2–32 gap. This pass does not claim that extension will meet
the gate: it needs implementation and hardware evidence. No managed patch metadata
exists because no patch was authored; vendor and pinned core were not edited.
Per the failed gate, production replacement stopped.

## Live code and validation

Both `worker_lanes.h` enqueue and small prequeue calls remain live. Runner
construction, declaration, ownership/layout binding, load/prime, all lane scratch,
weight residency/movement, park/drain, actual helper harness and CPU reference
remain live. None can be deleted from these results. Sidecar and route-completeness
code were not changed. Production code change is **+0/-0**.

Fresh masked native engine graph built worker and mailbox successfully. Scoped
moe-remote host tests passed 56/56, including the factory-bind target. The separate
masked core/lab suite result and raw hashes are in `receipt.json`. No actual engine
declare/start/canary or native enqueue migration was attempted, so neither is
claimed. RUM16/RUM19 stay pending; RV9820 records and closes the incorporated
findings. GPU3 and the XTX-pair leases were released after measurement.

Raw harness inputs, sources, binaries, logs and event receipts are preserved under
`$BC_WORK_ROOT/work/native-helper-adapter-3`; their hashes are in `receipt.json`.
The requested coordination report is maintained outside Git. Local commit only;
no push, PR, merge, worktree cleanup or production activation belongs to this pass.
