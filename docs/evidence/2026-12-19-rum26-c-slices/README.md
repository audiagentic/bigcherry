# RUM26 C1-C3 card qualification (2026-12-19)

Setup: flashnext-4gpu layout of the 2090.33.1 release, two_build_check (`tools/lab/radiance/two_build_check.py`), greedy 28476-token prompt, alternating builds, replies compared token by token. Builds under `<work-root>/builds/...`; run folders under `<dev-root>/tmp/bigcherry/rum26-c*` (not kept). Baseline for each slice is the previous merged state; Gate E on 2090.33.1 passed (142.2 / 208.0 decode tok/s).

| Slice | PR | A (baseline) | B (slice) | ms/step A | ms/step B | Replies |
|---|---|---|---|---|---|---|
| C1 A/A | - | 2090.33.1 | 2090.33.1 | 20.85, 20.97 | - | identical |
| C1 | #3183 | 2090.33.1 | C1 build | 20.61 / 20.89 / 20.97 | 20.69 / 20.85 / 20.97 | identical |
| #3145 (many-row GEMM zero fill) | #3145 | main + C1 | #3145 rebased | 20.85 / 20.95 / 20.99 | 20.84 / 20.90 / 20.83 | identical |
| C2 | #3187 | main + C1 | C2 | 20.95 / 20.84 / 20.99 | 20.85 / 20.82 / 20.87 | differ (see below) |
| C2 IQ8R (qwen4 tp2xtx + R9700 helper) | #3187 | main + C1 | C2 | 11.33 / 11.31 | 11.33 / 11.32 | identical |
| C2 IQR | #3187 | main + C1 | C2 | 20.39 / 20.35 | 20.36 / 20.37 | identical |
| C3a | #3194 | 2090.33.2 | C3a | 20.72 / 20.76 | 20.85 / 20.98 | identical |
| C3b | #3196 | 2090.33.2 | C3b | 20.82 / 20.84 | 20.93 / 20.91 | identical |

C2 replies differ by design: the lane footprint shrank, so the derived helper budget grew and the helpers own 9723 / 9723 / 1583 experts instead of 9587 / 9587 / 1549 (+306 experts, about 0.72 GiB). Different placement changes the combine rounding (the same class as the N4 result: one bf16 rounding on about 3% of bytes). Speed is level.

C3a/C3b show B 0.1-0.2 ms/step above A; earlier A/A pairs on this layout spread 20.82-20.99, so that is inside the run-to-run spread, not a measured regression.

Unit harness (`tools/lab/radiance/w4-replay-hash.sh`, helper0 on a gfx1100 card, the four largest captures of the 2026-12-06 anchor replay set, one manifest layout): installed 2090.33.2 (before C3b) and the C3b build (all of C1-C3 merged) give the same result bytes for every capture:

| Capture | Rows | fnv64 (both builds) |
|---|---|---|
| layer 21 | 2048 | ab1818cdc3c8cd42 |
| layer 10 | 1728 | aaead11702ca584c |
| layer 32 | 1024 | 32abff84d6e38478 |
| layer 10 | 393 | 25ce183a3b6b0381 |

(The 2048-row hash 90571fc20707b93e recorded earlier in RUM26 was taken with another manifest and expert subset, so it is not comparable with these.) 2090.33.2 already contains C1, #3145 and C2, so this compares the C3 slices; the C1/C2 and #3145 legs are the whole-chain reply comparisons above. A/A was run for C1 only. C3c is lab-only and was only test-checked.

## Regression check, all slices together

Baseline: built from tag `bc-radiance-2090.33.1` (before every slice). Current: main with C1-C3 and #3145. flashnext-4gpu, 28476-token prompt, greedy.

| Run | Rounds | ms/step (mean) | Replies |
|---|---|---|---|
| A/A baseline | 4 | 20.87, 20.77, 20.76, 20.83 and 20.54, 20.97, 20.80, 21.00 | identical, 240 steps |
| A/B | 4 | A 20.87, 20.97, 20.82, 20.82 (20.87); B 20.83, 20.77, 20.77, 20.96 (20.83) | differ: B 248 steps |
| A/B, helper `budget-mib` pinned to the baseline's (23174, 3745) | 1 | A 20.76, B 20.87 | identical, 240 steps |

No speed regression. The unpinned reply difference is the placement change from C2 (helpers own 9723/9723/1583 experts instead of 9587/9587/1549); with placement equal the replies are identical.

`w4-replay-hash` on the baseline and on current (manifests from the pinned round) gave the four hashes in the table above, identical; this covers C1, C2 and #3145 as well as C3.

Patch tests with `RADIANCE_SRC` set: 1552 run, one failure, the stale #3194 assertion fixed by #3208.

Not covered: output quality under the changed placement (no KLD), other models and layouts, long-context or concurrent load, production, and policy calibration (a fresh calibration cannot complete since before #3194; tracked in RUM54).
