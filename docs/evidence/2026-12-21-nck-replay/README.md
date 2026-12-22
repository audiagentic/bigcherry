# Nano replay and qualification

Historical development record from the 2.11 experiments. Commands and candidate names refer to the experimental branch. See the [release measurements and final quality decision](../2026-12-22-nemochonk/README.md) for deployment.

These tests continue the [first-divergence experiment](../2026-12-21-nck-trace/README.md).
The MXFP4 body, IQ8R head, exact wire, BF16 cache and 2048-token chunk limit
are fixed. A uses the two XTX cards for dense FFN. B adds the R9700. Both
use 10/10/4 GDP heads and 1536/1536/1024 shared widths. The R9700 holds
all sparse KV. Helpers and MTP stay off unless stated. All device runs use
the whole-GPU lease with a memory preflight.

## Managed quality

The managed dot2 build used 164/164/184 experts. Each comparison uses
7,104 teacher-forced positions over four documents. The single-card
reference log probabilities, token IDs and top predictions matched the
private trace reference byte for byte.

| Layout vs TP1 | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|
| A | 0.006610 | 0.158813 | 96.23% | 1.001137 |
| B | 0.006293 | 0.147492 | 96.23% | 1.000796 |

Both miss all three NCK07 thresholds of mean KL at most 0.00307, p99.9
at most 0.084 and top-1 at least 96.8%. Leave promotion disabled.

## Router intervention

Force TP1's IDs and weights before scatter for the first 32 causal rows of
the first qualifying chunk. Re-read all 28 routed blocks on all three ranks.
Every forced ID and weight matched. Compare the residual streams at the
block 39 FFN input with TP1 using relative L2.

| Layout | Changed top-10 sets before | After | Ordinary error | Forced error |
|---|---:|---:|---:|---:|
| A | 428/896 | 0/896 | 0.09784 | 0.04026 |
| B | 378/896 | 0/896 | 0.06737 | 0.03957 |

Routing amplifies the divergence. Holding it fixed leaves substantial
error. The intervention includes both membership and weight changes.
It gives no full-corpus KL result. Ignore the forced router margins since
the overwritten IDs may disagree with the local logits.

## Two-piece GDP projection

The private GDP plugin reported the split on all three ranks for a 1734-row
step with the first 896 rows in piece one. Minimum size was 256. Each
layout recorded a separate serial reference. Self repeats serial in a fresh
process. Pipe enables the split against that serial reference. TP1 compares
another split run to the single-card reference.

| Layout | Test | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---|---|---:|---:|---:|---:|
| A | Self | 0.003080 | 0.068051 | 97.49% | 0.999334 |
| A | Pipe | 0.002468 | 0.065057 | 97.86% | 1.000451 |
| A | TP1 | 0.006632 | 0.162746 | 96.21% | 1.002213 |
| B | Self | 0.004041 | 0.094839 | 97.26% | 0.999146 |
| B | Pipe | 0.003876 | 0.074544 | 97.16% | 0.999033 |
| B | TP1 | 0.006427 | 0.125768 | 96.23% | 1.000159 |

Fresh-process serial variation prevents attributing the change to the
pipeline. First self KL above 1e-5 by document was at zero-based offsets
192, 200, 204, 192 for A and 204, 73, 64, 204 for B. Both split layouts
miss the TP1 quality gate. The rocprofv3 kernel trace timed out on AQL
before scoring any positions. Exclude it from performance evidence.

See the [lab guide](../../../tools/lab/radiance/README.md#nano-first-divergence-and-pipelined-prefill)
for private replay, intervention and repeat instructions.

## Managed dot2 wall comparison

Run three independent ABBA blocks with 150/150/212 experts using
`nck07_trial.py --mode abba --blocks 3 --experts 150 --auto-port`.
Each trial starts a fresh owner. All twelve answer checks passed and
the mover summaries confirmed residency. Compute the two arm means
within each block and a two-sided Student interval on the three paired
differences with two degrees of freedom.

| Metric | A | B | 95% interval for B minus A |
|---|---:|---:|---:|
| Single tok/s | 128.63 | 129.25 | −0.01 to +1.25 |
| Four clients tok/s | 353.81 | 357.28 | +1.20 to +5.73 |
| Single decode ms/step | 7.481 | 7.443 | −0.0746 to −0.0004 |
| Four clients ms/step | 9.862 | 9.795 | −0.0735 to −0.0592 |
| 8K first token s | 3.338 | 3.358 | −0.024 to +0.064 |
| 32K first token s | 13.511 | 13.558 | −0.066 to +0.160 |

Prefer B for further aggregate throughput tests. The effect is small.
The single-request wall and first-token intervals include zero. The
32K prompt rates including first-token latency are about 2.42K tokens/s.
These trials do not establish the 1M capacity of this split. Retain the
separately tested 204/204/104 capacity layout. Test numerical quality
again on the exact placement before any serving decision.

## Fresh-process comparison

Three serial dense A processes captured 512 rows of the first qualifying
step. Each pair compared 1,356 files across all ranks. Against run one,
run two first changed GDP output activation scales on XTX rank 1 at
block 35, row 448, scale group 0. Twenty-three rows changed. Run three
first changed scales on XTX rank 0 at block 2, row 448, group 3. Forty-nine
rows changed. Its first code difference followed at row 449. The preceding
block inputs matched. The taps bound the difference between mixer input
and quantized GDP output. They do not identify a particular kernel.

A separate managed 100-request repeat of the short greedy chat probe
returned raw token 34 every time. Within each layout the score also
matched exactly, −3.652260716080491e−9 for A and −3.984141017099319e−9
for B. This tests a short prompt within one process. It cannot establish
long prefill repeatability.

## Shared branch and device overlap

The opt-in shared branch repeated the independent serial recording for
each layout with the same 164/164/184 ownership.

| Layout | Test | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---|---|---:|---:|---:|---:|
| A | Self | 0.004110 | 0.088515 | 96.88% | 1.001400 |
| A | Pipe | 0.004202 | 0.080673 | 96.90% | 1.001780 |
| A | TP1 | 0.006550 | 0.166807 | 96.04% | 1.000771 |
| B | Self | 0.002378 | 0.064613 | 97.73% | 0.999488 |
| B | Pipe | 0.002973 | 0.075770 | 97.47% | 0.999833 |
| B | TP1 | 0.006375 | 0.124767 | 96.04% | 0.998304 |

A private AQL executable collected device dispatch timestamps in independent
runs. The sample uses up to 512 outstanding signals per host thread and
omits busy slots, unretired signals, recorded commands and dispatches
already carrying a signal. Adding completion signals can alter scheduling.
Measure the union of intersections of int8 prefill GEMMs and two-shot
reductions on distinct queues within each rank. Durations include stalls.

| Variant | Rank 0 ms | Rank 1 ms | Rank 2 ms |
|---|---:|---:|---:|
| A serial | 0 | 0 | 0 |
| A GDP | 13.52 | 34.50 | 35.25 |
| A shared | 23.86 | 26.26 | 20.31 |
| B serial | 0 | 0 | 0 |
| B GDP | 13.17 | 37.04 | 36.15 |
| B shared | 22.94 | 26.31 | 20.58 |

Both experiments overlap on all ranks. These intervals cannot be added
across ranks or interpreted as wall time saved. Keep serial as the fallback.

## XTX expert prefill

In the managed B 8192-row profile, the first XTX spent 921 ms in fused
expert up and 729 ms in down. The other XTX spent 835 and 667 ms.
The R9700 spent 98 and 74 ms. Its collective fraction was 83.3%.
Use the grouped projection to test local compute savings first.

Compare original, staged, staged, original in that order on XTX rank 0.
Run A then B for each library at 164/164/184. Each report checks 30
cases against libref with 810 capped. All 240 checked cases passed.
Worst relative L2 was 4.755e−5. The isolated sorted down GEMM uses
N=768, K=4096, top-10 and groups of 32. The ranges below cover the four
reported timings per variant in microseconds, six reps per timing.

| Rows | Original | Staged FP16 |
|---:|---:|---:|
| 128 | 3558.51–3685.41 | 1943.28–1998.92 |
| 512 | 5518.61–5546.63 | 2216.58–2254.18 |

The pinned patched translation unit with BC_NCK_WMMA compiled to the same
HIP fat binary as the private experiment, SHA-256
`4e91f07b87cae476c1a5b1666be1ed5084e4a5b16c7e91f605f59b5cf0b78e4a`.
These are synthetic grouped rows. The fused up GEMM uses a separate kernel.

## Route accounting

With 164/164/184 and no helper, the first four-document run credited all
1,990,240 prefill selections. A contiguous 150/150/212 replay assigns
589,453 / 583,361 / 817,426 selections. The R9700 gets the most rows in
all 28 layers. At 164/164/184 the counts are 640,838 / 660,960 / 688,442.
This is an accounting check. A timing model needs a matched calibration.

Separate managed statistics runs captured 41,078 pure prefill tokens,
1,298 decode tokens and 302 mixed tokens per layout. All ranks reported
15,596 credited histograms and zero dropped, unmapped or unclassified.
The A prefill had 3,935,077 / 3,429,683 / 4,137,080 selections. B layer 30
had 410,779 of 410,780 expected prefill selections. Reject this sample
from placement estimates until the deficit is explained. Both decode
samples accounted for 363,440 selections. Mixed steps stay separate.

For the histogram runs the live preflight was recorded inside the lease,
but the threshold check accidentally read the prior ABBA log. Reviewing
the actual log showed no compute PIDs and at most 60 MB in use. The
subsequent scripts check the live sample.

## Precision and GDP scan controls

Private diagnostic builds retain 164/164/184, serial prefill and exact
wire. The projection probe computes signed integer dots per 128 codes,
applies the activation and weight scales and combines partials in FP32
before BF16 narrowing. The latent probe widens the routed gather and
reduction. The shared probe disables the folded FC2 reduction. The FC2
control keeps FC2 replicated. Each cell is a fresh four-document run
against the fixed R9700 recording. These slow probes are for attribution.

| Intervention | A mean KL | B mean KL | A p99.9 | B p99.9 |
|---|---:|---:|---:|---:|
| Control | .006613 | .006389 | .146954 | .120999 |
| GDP | .006283 | .006381 | .132670 | .184590 |
| Dense | .006582 | .006660 | .140806 | .137611 |
| Shared | .006404 | .006585 | .128591 | .148297 |
| Latent | .006565 | .006357 | .164992 | .117750 |
| All widened | .006393 | .006542 | .141532 | .156127 |
| Replicated FC2 | .006352 | .006157 | .135443 | .120371 |

Top-1 ranged from 95.85% to 96.35%. No intervention qualified. The
variation between fresh processes precludes ranking these small changes.

Select the existing 16-wide scan instead of the 16-wave, 32-wide scan
for small head counts. Compare a fresh recording for each layout with
a second launch of that layout, then with the fixed TP1 recording.

| Changed ranks | Layout | Self mean KL | TP1 mean KL | TP1 p99.9 | TP1 top-1 |
|---|---|---:|---:|---:|---:|
| Both XTX | A | .000941 | .006248 | .111422 | 95.88% |
| Both XTX | B | .002524 | .006244 | .100356 | 96.26% |
| All | A | .002966 | .006601 | .142842 | 96.11% |
| All | B | .002790 | .006329 | .138739 | 96.33% |

Repeating the all-rank self test gave .003453 for A and .002447 for B.
Keep the production scan selection unchanged.

Changing the XTX barriers to full workgroup synchronization in a separate
A control gave .002583 and .003210 mean self KL. Against TP1 it gave
.006807 mean KL, .167625 at p99.9 and 96.33% top-1. The barrier change
alone does not resolve the discrepancy.

## Exact throughput placement

The managed 150/150/212 rerun used a new TP1 recording. Its tokens,
top predictions, FP16 log probabilities and FP32 row data matched the
prior managed 164/164/184 trial's TP1 recording byte for byte.

| Layout | Mean KL | p99.9 | Top-1 | PPL ratio | Cold 32K retrieval | Output tokens | Total s |
|---|---:|---:|---:|---:|---|---:|---:|
| A | .006364 | .133952 | 95.93% | 1.000724 | 3/3 | 329 | 16.12 |
| B | .006326 | .136289 | 96.20% | 1.002763 | 3/3 | 481 | 17.35 |

Each cold prompt contained 32,256 uncached tokens, seed 20261221.
Total time includes the different amounts generated. Both retrieval
probes passed, both numerical comparisons failed. A small average PPL
change can coexist with changed token preferences. The corpus gives
no estimate of the frequency of wrong answers on user tasks.

The first private wall sweep completed A baseline then stopped on port
reuse. Exclude the incomplete sweep. The retry requests a fresh loopback
port for each launch.

## Reference sensitivity and position

Use the RAD08 approach of looking at individual scored positions. Run
`python3 tools/lab/radiance/nck13_positions.py REPORT.json ...` on
the original host with the reference directory and adjacent native
`.rows` file. Check the model, corpus, row counts and document offsets,
then recompute mean and p99.9 KL, PPL ratio and top-1 agreement from
the rows. The script also measures the natural-log probability gap
between TP1's two best tokens. These diagnostics do not change NCK07.

| 150/150/212 | Changed predictions | Gap ≤ 0.25 | Gap > 1 | Largest gap and reference row |
|---|---:|---:|---:|---|
| A | 289 | 256 | 1 | 1.574 at 4270 |
| B | 270 | 235 | 1 | 1.548 at 4273 |

Both largest gaps occur in the third document. The first position with
KL above 0.00001 was position zero for every TP3 versus TP1 document.
For a separate repeatability test use the serial self comparisons from
the GDP and shared pipeline controls, the XTX v16 and all-card v16
controls, repeated all-card v16 and both barrier A comparisons. In
these 12 reports, every one of 48 document starts of measurable drift
fell at position 64, 67, 68, 72, 73 or 76 modulo 128. These observations
reuse the same four documents. They suggest a tile boundary to probe,
without identifying the operation responsible. The threshold above is
a locator for traces only.

### Common scores and fused recurrence

For prefill steps above 64 rows, have rank 2 project the router scores,
zero the other ranks' buffers and sum in FP32 before selection. All six
histograms passed the per-layer audit for 7,108 tokens. Mean KL against
TP1 remained .006435 / .006409 for A / B on stock scans, .006502 /
.006391 with v16 on all cards, and .006359 / .006436 with full barriers
on the XTX cards. A common score buffer alone did not qualify either
layout. This intervention leaves the smaller steps unchanged.

A separate control forced the XTX GDP chunk fallback that fuses preparation
and recurrence. Self mean KL was .002789 / .003193, and TP1 mean KL was
.006227 / .006321. The separation into two kernels cannot by itself
account for the variation.

### Whole-model prefill screen

Fresh private processes with 150/150/212, exact wire, no helper, 2,048
rows per step and a fresh loopback port per launch. Run A then B.
Each variant changes one feature from the baseline. All eight short
answer checks returned 4. Each pipeline logged its split on all three
ranks. The 8,190 and 32,766 token prompts had zero cached tokens.

| Layout | Variant | Single tok/s | Four tok/s | 8K first s | 32K first s |
|---|---|---:|---:|---:|---:|
| A | Serial | 128.54 | 353.56 | 3.457 | 13.813 |
| A | Staged XTX down | 128.72 | 360.38 | 2.881 | 12.025 |
| A | GDP pipeline | 128.61 | 351.00 | 3.519 | 14.181 |
| A | Shared pipeline | 128.72 | 354.35 | 3.448 | 13.824 |
| B | Serial | 129.51 | 352.49 | 3.471 | 13.932 |
| B | Staged XTX down | 129.35 | 360.22 | 3.004 | 12.147 |
| B | GDP pipeline | 129.39 | 355.83 | 3.536 | 14.202 |
| B | Shared pipeline | 129.41 | 354.67 | 3.454 | 13.874 |

One sample per cell. The 32K latency reductions with staging were 12.9%
and 12.8%. The corresponding cold rates were 2,725 and 2,697 tokens/s
including first-token latency. Hold both pipeline variants back. Measured
overlap alone did not translate to a repeatable wall gain.

Managed build nck15-staged-tile-02 succeeded. Its full HIP object differs
from the private benchmark build. The extracted gfx1100 device code
section for r3d_moe_gemm_mxfp4a8 matched byte for byte, SHA-256
`9114f9e510fb78a3c4309e533616a6afcc012cdb411069a346960d85ad673354`.

A fresh managed 150/150/212 comparison against the matching TP1
control on 7,104 positions still failed NCK07 in both layouts.

| Layout | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|
| A | 0.006517 | 0.139792 | 95.89% | 1.000247 |
| B | 0.006276 | 0.115098 | 95.96% | 1.001535 |

### Cold GDP stage isolation

On the first 1,734-row A step, require one sequence and zero prior
context. Reissue the input projection, AB coefficients, convolution
and gate six times each, and the recurrent chunk twelve times. Compare
each stage to its first invocation with a synchronized copy. For the
gate this probe compares scales only. All four runs logged 480 stage
checks each (32 blocks × 3 ranks × 5 stages). No worker or drafting.

| Control | Rank 0 changing input projections | Rank 1 | Rank 2 |
|---|---:|---:|---:|
| Stock | 6 | 9 | 0 |
| 64-row XTX input GEMM | 1 | 4 | 0 |
| XTX v16 scan | 5 | 4 | 0 |
| XTX fused recurrence | 4 | 4 | 0 |

All other sampled stages repeated exactly. In the stock run block zero
on rank 1 first changed at row 832 column 4800. With the 64-row tile,
one change began at row 12. The evidence points upstream of the scan
at the INT8 projection. This is distinct from the reproducible effect
of splitting BF16 outputs. See the projection checks.

### INT8 projection with fixed activation codes

Use the projection checks
on both XTX cards. Both stock and the stronger synchronization control
passed 160 calls per GPU against the unit-weight signed CPU dot
reference. Each compared 2,130,739,200 BF16 outputs per GPU. This
fixture does not reproduce the in-model fault.

At 164/164/184, the first 1,734-row step exposed it with the original
model weights and six repeated projection calls per block. Input
codes and scales remained byte-identical. Stock changed in 3/32 blocks
on XTX 0 and 8/32 on XTX 1. The R9700 changed in 0/32. Replacing the
tile's LDS barrier with full synchronization, synchronizing again
before staging and before folding, and making scale stores single-writer
gave 0/32 on each of the three ranks. This bundles multiple changes.

Inspect the gfx1100 128-row symbol in the code object with
`llvm-objdump -d`. In the stock build, the two LDS stores at
0x707fbc and 0x707fc4 are followed by a loop branch to 0x706494.
The branch skips the wait at 0x706334 and reaches the workgroup
barrier at 0x7064e4 without an intervening LGKM wait. A targeted
wait on this path needs a separate test.

Use the stronger synchronization control without the projection
instrumentation. Capture once then start fresh processes for self
and TP1. Keep the same 164/164/184 experts and 7,104 positions.

| Layout | Reference | Mean KL | p99.9 KL | Top-1 |
|---|---|---:|---:|---:|
| A | Self | 1.840e-7 | 1.274e-6 | 100% |
| A | R9700 | 0.006644 | 0.161695 | 96.21% |
| B | Self | 1.844e-7 | 1.258e-6 | 100% |
| B | R9700 | 0.006308 | 0.115642 | 96.17% |

Self agreement recovered. The single-card difference persists.
Requalify comparisons between split layouts after the correction,
including the 6900 XT helper-on versus helper-off test. Do not
attribute the previous self variation to the expert policy.

### Targeted correction

In the private gfx1100 INT8 prefill header, add only
`s_waitcnt lgkmcnt(0)` with a compiler memory clobber immediately
before the tile barrier. The checked-in rewrite enables this for
the Nano build's i8a8 translation unit. Verified the generated
header against the private source with the switch enabled and
against the previous header with it disabled. A managed rebuild
and timings on the staged expert build remain outstanding.

The [offline check](../../../tools/lab/radiance/lds_check.py)
flagged the stock loop barrier and passed both corrected binaries.
Both XTX cards passed all 160 CPU reference comparisons. Fixed-code
A projection checks were stable across six repeats on all 96 rank
and GDP block combinations. A then B each reproduced the full
synchronization control's `logp.f16`, `tokens.i32`, `rows.f32`
and `top.bin` byte for byte. Fresh self comparisons repeated the
100% agreement and mean KL of about 1.84e-7. This isolates the
missing wait as a sufficient correction for the observed XTX
variation. It leaves the numerical gate against TP1 open.

The local upstream 2.12.0 source at
`45bdf760b6269c60f172a84ff5cad84107717569` retains the tile call
to `lds_barrier()` and the gfx12-only explicit drain in
`r4d_common.h`. Recheck the emitted code on a new toolchain or
source pin before deciding whether to retain the rewrite.

### Staged XTX plus targeted correction

Relink the managed staged build's XTX plugin in private storage with
only the corrected i8a8 object. Use 150/150/212 ownership, A before B.
Compare to a new self recording for each layout, then to the staged
build's R9700 control. Use `nck13_positions.py --model-root "$MODEL_ROOT"`
when the native owner records a relative filename and the direct trial
records an absolute path. This accepts alternate names only when both
resolve to the same file. It preserves the reference metadata check.

| Layout | Self mean KL | Self top-1 | TP1 mean KL | TP1 p99.9 | TP1 top-1 | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| A | 1.839e-7 | 100% | 0.006373 | 0.132572 | 95.96% | 1.000431 |
| B | 1.836e-7 | 100% | 0.006302 | 0.119095 | 96.04% | 1.002322 |

No self position exceeded 1e-5 KL. Against TP1 every document exceeded
it at position zero in both arms. In A, 252 of 287 top-token changes
had a reference margin at most 0.25. In B, 248 of 281 did. Each had
one change with a margin over 1, at row 4270 for A and 4713 for B.
Do not dismiss all remaining differences as near ties. The corresponding
two-worker C comparison also differed at position zero on all four
documents and changed 292 predictions, including one margin over 1.

The first wall script stopped before launching the server because
its lab directory was relative to the wrong parent. The corrected
retry under a new GPU lease ran A then B. Both answered 4 and
stopped, held 1,048,672 BF16 KV tokens in four 262,144-token slots,
and reported no promotions, demotions or staging on any rank.
Both prompts had zero cached tokens. The host-local relink is a
diagnostic. A managed build with the fix remains to be qualified.

| Corrected layout | Single tok/s | Four tok/s | 8K first s | 32K first s |
|---|---:|---:|---:|---:|
| A | 128.85 | 353.91 | 3.200 | 11.888 |
| B | 129.47 | 361.03 | 2.997 | 12.091 |

These single observations favor B for decode. The [four-card helper
comparison](../2026-12-21-nck10-helper/README.md#flash-next-combine-and-fourth-card-comparison)
favored C for prefill. It used the same model and prompt harness
but a separate build and native helper owner. Keep these as candidate
results while the single-card quality difference remains unresolved.

### Development rebuild and native trunk reference, 2026-12-22

The production build refused a dirty worktree. Keep the other planning
edits intact. The development campaign used the pinned 2.11.0 stock lane
with nck04-sparse-i8 at 97d0cffc5, development provenance, and the FFmpeg 6
pkg-config directory. Only docs and lab paths were dirty. The compiled
gfx1100 INT8 object passed the LDS wait audit. The fresh R9700 IQ8R
recording matched the staged control byte for byte in tokens, top entries,
row statistics and vocabulary log probabilities. The managed A then B
runs at 150/150/212 reproduced the two corrected TP1 comparison rows
above, including identical per-position binary reports. Both fail NCK07.

Use the [same pinned conversion revision](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/tree/a917529abc0e5ae385d600b3dcab8bd0980ad584)
for `nemochonk-nano-native.rad` (63,139,196,928 bytes, SHA256
`c2d70795114550f5e859eef37ed381adcd381ecf4a0504316b8a67457d7934e4`).
The native trunk is BF16. Routed experts retain the original MXFP4.
Record the staged build's R9700 native control with 55,000 MiB host pool,
8,192 context, batch 2,048, one sequence, BF16 cache, no draft or pipeline,
and the same four documents. Token IDs matched. Run
`nck13_paired.py NATIVE_RECORDING IQ8R_RECORDING` on the 7,104 scored rows.
The IQ8R A/B inputs are the corrected staged recordings. This comparison
between recordings is diagnostic. It includes FP16 rounding of both tails.
As a check, scoring B against IQ8R TP1 offline gave 0.00630222 mean KL
versus 0.00630210 from live logits and identical top-1 and PPL ratio.

| IQ8R layout vs native TP1 | Mean KL | p99.9 KL | Top-1 | PPL ratio |
|---|---:|---:|---:|---:|
| TP1 | 0.006476 | 0.123217 | 96.002% | 1.001918 |
| A | 0.006460 | 0.139238 | 96.073% | 1.002350 |
| B | 0.006598 | 0.115146 | 95.678% | 1.004244 |

B matched 23 fewer top tokens than TP1. A had the worst tail. Neither
matches or improves all three metrics relative to the repeatable IQ8R
control. The four documents cannot establish task-level equivalence.

### Ordered gather diagnostic

In an isolated plugin, replace each rank's weighted partial with ten
768-wide FP32 planes in router order, the R9700 weights and one presence
count per slot. Pad to 7,808 floats per token, reduce via exact wire,
require every count to equal one and accumulate in slot order with
FP32 FMA before rounding once to BF16. This increases traffic and
synchronizes for validation. Exclude it from timing. The first probe
failed at the join. With explicit status readback A reported an invalid
count in the second document at zero-based row 891, slot 8. All ranks
reported the same location. This check alone cannot distinguish missing
from duplicate contributors or determine whether the regular execution
path encounters the same event.

Repeating with the R9700 router projection shared on steps over 64 rows
completed all rows and all 84 rank-layer declarations per arm. Relative
to TP1, A measured 0.006150 mean KL, 0.110875 p99.9 and 96.256% top-1.
B measured 0.006621, 0.120984 and 96.129%. Neither qualified. Shared
scores and a fixed gather order together do not recover TP1 parity.

### Paired comparison with IQ8R TP1

Run the offline comparison above with `--baseline IQ8R_TP1_RECORDING`.
Each row compares the indicated IQ8R placement to IQ8R TP1, scoring
both against native TP1. Draw four documents with replacement in all
256 possible orders. Divide each sum of paired differences by the
total selected positions, then take the 2.5th and 97.5th percentiles.
The agreement deltas below are percentage points.

| Arm | Mean KL change [95%] | Top-1 change [95%] | TP1 only | Arm only | Both match | Neither |
|---|---:|---:|---:|---:|---:|---:|
| A | −0.000016 [−0.000248, +0.000205] | +0.070 [−0.257, +0.435] | 131 | 136 | 6689 | 148 |
| B | +0.000122 [−0.000129, +0.000360] | −0.324 [−0.812, +0.306] | 138 | 115 | 6682 | 169 |

All four intervals include zero. Only four independent document blocks
are available. This cannot demonstrate non-inferiority. Keep NCK07 open.

A separate native-trunk test first failed at declaration because NCK06
requires an INT8 scale group of 128. In an isolated architecture build,
condition that requirement on `m.trunk_i8` and leave all INT8 checks in
place. Compare native-trunk A then B to the earlier native R9700 recording.
A measured 0.005654 mean KL, 0.129492 p99.9 and 96.509% agreement.
B measured 0.005530, 0.110770 and 96.481%. These cross-build screens
also miss the limits. No shared patch change follows from this experiment.

### Packaged layout A smoke

The layout A candidate
ran under the development owner on the three engine cards. After the
owner entered running state, call `nck04_depth.probe` with size 34,816 and
seed 4732. Input SHA256 was
`38c6c9e0e351ea5cfbf3503bec94bd9fa084ab769bcc38f828fdfcd85a57f2a4`.
The response recovered all facts at offsets 3430, 17152 and 30873.
The request used 34,304 prompt tokens, zero cached and 268 generated.
A separate arithmetic probe answered 4 with finish reason stop.
The engine reported 1,048,672 pooled tokens, 9.05 GiB KV on the R9700,
zero promotions, demotions or staged dispatches on all ranks, and
a clean owner stop. This smoke does not clear NCK07.
