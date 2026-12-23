# Native grouped gate projection on gfx1100

Compare stock `3403324d68d65af08967747185a86a52` and candidate `c47fd1f4883e1c49d495c5eed25ff0da` at stock power. Both use the [S ownership and cache](../2026-12-23-nck22-matrix/README.md) with eight clients sharing 262,144 BF16 tokens. Adaptive MTP is capped at three with block verification. The row name and the decode kernels stay fixed. Comparing the two built libraries with `kernel_code_compare.py` found 17,175 common symbols unchanged, none removed and only the new kernel and descriptor added.

## Arithmetic and dispatch

The original 32, 64 and 128 row tiles spilled registers. Forcing the original 16 row tile cost 7.43 ms at 2,048 tokens compared with 7.40 ms before, so a dispatch change alone did not solve the problem. The native 16 by 128 tile uses 162 VGPRs, 13,856 bytes of LDS and no private storage or spills in the device object. It widens E2M1 and E4M3 exactly to BF16 for WMMA. This is the fused up projection. Down projection and short decode have separate implementations.

The first implementations changed rounding. Even matching scale groups left 17 different output bytes at 2,048 tokens. The old fragment loader paired K groups in order 0–3, 8–11, 4–7, 12–15. Restoring that order in both operands removed the differences. The original reduction groups span one, two or four adjacent waves depending on the route count per expert. Fold scales only when the whole group permits it.

## Engine screen

The [first timing](first.json) cut uncached time to the first generated token from 12.190 to 10.037 seconds at 32,768 and from 49.555 to 39.827 seconds at 131,072. All three movers recorded 1,535 dispatches and zero promotions, demotions or staged copies. The first greedy throughput at one, four and eight clients was 184.64, 397.10 and 501.52 tokens/s. At temperature one it was 183.17, 347.41 and 475.72. The first solo and sampled four-client measurements are lower than the earlier S control. They need paired repeats.

The separate [synchronized profile](profile.json) records milliseconds per pass, with 128 solo, 95 eight-client and 27 cold passes. All three ranks matched in collective counts at 107 sites for decode and 163 for prefill. On 32K the trunk gate projection summed to 3.422, 3.107 and 0.340 seconds before and 1.015, 0.889 and 0.341 after. Estimated R9700 excess time in collectives dropped from 5.69 to 3.05 seconds. The common component of collectives still accounts for 4.44 seconds. These are per-rank intervals and overlap. Do not add them to wall time.

The [paired test](paired.json) scored 4,202 positions across 16 documents with drafting disabled. Relative to quantized TP1, both scored against the BF16 trunk, mean KL increased by 0.000397 (95% interval −0.000075 to +0.000794). Top-1 agreement was 96.64%, down 0.214 percentage points (−1.030 to +0.699). Both intervals include zero, passing NCK07. This test cannot exclude a small loss. Only TP1 matched at 75 positions and only the candidate at 66.

## Review corrections

The [first ABBA retrieval record](initial-retrieval.json) belongs to the initial screen only. Each fresh start used `nck04_depth.probe` with size 250512, seed 7193, whole records and 4,096 output tokens available. All four requests recalled the planted codes in order. The initial candidate cannot be promoted from these measurements.

Review identified an error on later expert cohorts. Their offsets index the whole buffer, while the dispatch starts counting jobs from zero. Subtract the first offset before converting offsets to job indices. Compare the bytes of both output planes before the first row against the initial sentinel, independently of the live-row comparison. Offsets 17 and 32 passed this check on build `da47d7dc5de6f74e1094de8607628cc1` in the strided arm. The expanded fixture with E8M0 code 255 exposed a separate difference at conversion. The grouped quantizer applies a lower and upper clamp before converting to E4M3. Restore the same order even when the value is NaN.

## Decode consistency before splitting prefill

NCK23 measurement 4 used a private diagnostic architecture on build `c47fd1f4883e1c49d495c5eed25ff0da`. A synthetic 109-token input generated 300 tokens. After prefill, capture the first 64 target passes with one to four rows, outside draft passes. Read each completed wide residual at the following mixer junction or final tail write, and each top-k ID array after routing before the rotated input step. Synchronize each read. This excludes the probe from timing.

Each rank produced 2,560 residual and 1,792 routing digests with zero mismatches. Each record contained the pass number, block index, kind, byte count and 64-bit FNV-1a digest. All three 4,352-line files had SHA-256 `70dcdd3115b08d1957218428ccb9978b21fe0f977df74548bd3e9f56c7356f6f`. This establishes agreement on the measured trajectory only.

## Corrected build

The engine in `4255b2b92384ee82ba29d0d526e50244` includes the cohort offset correction and the explicit E4M3 clamp. The [public plugin comparison](plugin-comparison.txt) runs [nck24_gate.cpp](../../../tools/lab/radiance/nck24_gate.cpp) against the built libraries, stock first (arm 0), then candidate (arm 1), using the [lab instructions](../../../tools/lab/radiance/README.md#nck24-grouped-mxfp4-projection). Both processes exited zero. All 42 cells matched live codes and scale bytes. Both planes before the cohort remained untouched. Tests with 165 experts and N=1152 use K=128 with offset 17 and limit 8, then K=896 with offset 32 and limit 32. Both sets inject E8M0 codes 0 and 255.

All 40 wide cells were faster. At 2,048 tokens the serving shape dropped from 7.385 to 2.966 ms strided, and 7.462 to 2.940 ms with pointer tables. At 65 tokens the old dispatch remains active on both builds. The strided control moved from 2.019 to 2.001 ms and the pointer control from 1.987 to 2.005 ms. The built device code retained all 17,175 common symbols unchanged and added the kernel and descriptor only. The new function used 162 vector registers, zero private bytes and zero spills.

The corrected engine repeated the 16-document BF16 test. The full numerical summary matched [paired.json](paired.json) exactly, including the paired counts and confidence intervals.

## Three ABBA blocks on the corrected build

[All twelve starts](abba.json) used the same S layout. A is stock `3403324d68d65af08967747185a86a52`. B is `4255b2b92384ee82ba29d0d526e50244`. Each of the six adjacent pairs held one GPU lease. The order alternated AB and BA. Every start used a fresh server and all three ranks recorded zero expert promotions, demotions or staged transfers. All 12 uncached 250,000-token requests recovered the three codes in order with a stop finish. The input hash and generated lengths are in the linked measurements.

Each interval is the 2.5th to 97.5th percentile of mean B minus A over all 46,656 ordered resamples of six paired differences with replacement. The intervals describe these six pairs on this host. They do not include variation across new workloads.

| Cold prompt | Stock s | Native s | Time saved | Difference in seconds, 95% interval |
|---|---:|---:|---:|---:|
| 32,768 | 11.937 | 9.269 | 22.3% | -2.869 to -2.457 |
| 131,072 | 48.220 | 37.928 | 21.3% | -10.960 to -9.617 |
| 250,000 | 96.533 | 75.513 | 21.8% | -21.632 to -20.405 |

The two shorter prompts measure client elapsed time for one generated token. At 250K the server reports time to the first token. For decode, use the six prompts and 128-token replies in `nck18_mtp.run`. Throughput includes prompt processing. Step time is the engine decode metric. Adaptive verification depth was enabled in both arms.

| Temperature | Clients | Stock → native tokens/s | Difference, 95% interval | ms/step | Tokens/step | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 188.01 → 192.04 | +3.02 to +4.99 | 11.24 → 11.26 | 2.38 → 2.39 | 46.64 → 46.66% |
| 0 | 4 | 372.34 → 421.51 | +44.40 to +53.95 | 16.77 → 16.81 | 8.05 → 8.07 | 58.56 → 58.35% |
| 0 | 8 | 483.39 → 570.60 | +76.78 to +97.55 | 22.40 → 20.84 | 14.54 → 13.66 | 64.63 → 66.65% |
| 1 | 1 | 200.97 → 204.68 | +0.05 to +7.18 | 11.26 → 11.28 | 2.57 → 2.57 | 54.72 → 54.54% |
| 1 | 4 | 381.42 → 427.37 | +30.14 to +61.11 | 17.15 → 17.16 | 8.36 → 8.36 | 59.51 → 60.31% |
| 1 | 8 | 472.83 → 562.08 | +79.81 to +100.33 | 22.14 → 21.64 | 14.08 → 13.92 | 65.52 → 67.62% |

The throughput intervals favour the candidate in all six cells. All six decode step time intervals include zero. For example, greedy solo step time increased by 0.0164 ms with a paired interval of −0.0003 to +0.0326 ms. Treat the gain as faster completion of the tested workload, including prefill. No larger cache or pipeline was tested here.
