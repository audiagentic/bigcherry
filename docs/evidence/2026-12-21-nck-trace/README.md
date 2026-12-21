# Nano numerical and scheduling experiments

The goal is to localize divergence from the same-head R9700 control and
measure independent overlap opportunities. The [lab instructions](../../../tools/lab/radiance/README.md#nano-first-divergence-and-pipelined-prefill)
produce private architectures. These have no effect on managed serving.

## Expert placement after dot2

This preliminary 2048-row chunk sweep used the private normalized dot2
kernel, BF16 cache, IQ8R head, exact wire and no drafts or helpers. Each
row represents a single A then B comparison. A distributes the dense FFN
over two XTX cards, B over both XTX cards and the R9700. The R9700 holds
all sparse KV. The 6900 XT was idle. These measurements select a point
for a managed repeat. They do not establish a winner.

| Experts per XTX | R9700 experts | A single tok/s | B single tok/s | A four tok/s | B four tok/s | A 32K first s | B 32K first s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | 212 | 129.22 | 129.81 | 357.96 | 360.55 | 14.686 | 14.728 |
| 164 | 184 | 127.74 | 129.04 | 350.45 | 354.52 | 15.439 | 15.243 |
| 184 | 144 | 126.62 | 127.37 | 343.48 | 345.39 | 16.115 | 16.123 |
| 194 | 124 | 125.86 | 125.73 | 338.88 | 336.29 | 17.39 | 17.432 |
| 204 | 104 | 125.22 | 125.65 | 334.8 | 341.28 | 17.158 | 17.418 |
| 214 | 84 | 124.73 | 125.53 | 328.28 | 329.67 | 17.73 | 17.795 |

All twelve single-digit checks stopped with 4. All three mover summaries
in each run showed zero promotions, demotions and staged transfers.
150/150/212 gave the fastest decode in both arms. It is a 4 × 262144
candidate. The additional R9700 expert bytes compete with the second
million-token context.

## Managed baseline before dot2

Build `f50e2f4f5ad0ee578a8c664020c3ff27`, BF16, 154/154/204, 2048-row
chunks, no drafts or helpers. Each of three blocks used A, B, B, A. The
[paired analysis](abba-before-dot2.json) takes a Student interval over the
three block differences. All twelve trials verified resident experts.

| Metric | A | B | 95% interval for B minus A |
|---|---:|---:|---:|
| Single tok/s | 62.325 | 62.563 | +0.195 to +0.282 |
| Four tok/s | 163.335 | 165.248 | −0.159 to +3.986 |
| Single ms/step | 15.766 | 15.702 | −0.086 to −0.042 |
| Four ms/step | 22.971 | 22.733 | −0.284 to −0.193 |
| 8K first token s | 3.422 | 3.372 | −0.091 to −0.009 |
| 32K first token s | 13.732 | 13.597 | −0.390 to +0.120 |

B has a small single-stream advantage here. Re-estimate after the expert
kernel change. Do not pool observations from different placements or builds.

## Managed dot2 first check

Build plan `b1e4600b78a7bdb2e3b21ae43bbdc495`, 164/164/184. A delivered
127.55 single and 349.71 aggregate tok/s, with 3.470 s to the first 8K
token and 13.982 s at 32K. B gave 128.47 and 352.34 tok/s, 3.474 and
14.016 s. Both used 2048-row chunks, IQ8R, BF16 cache, exact wire and
no drafts. The signed projection checks at K=768 and 4096 and the product
test reported zero errors. A recovered all three facts on 32256 uncached
prompt tokens with a 512 token output reserve. The complete request took
16.31 s. See the [cold result](cold32.json).

## NCK13 serial comparison

Same build, same model and 164/164/184. The private trace architecture
sampled the leading 32 rows of the first large prefill. The TP1 record
and self, A and B used 7104 teacher-forced positions, 4 documents,
2048-row chunks, one sequence, 8192-token cap, BF16 KV, no drafts,
helpers or pipelines. Full-logit comparisons used the same IQ8R head.

| Arm | Mean KL | p99.9 KL | Top-1 | PPL |
|---|---:|---:|---:|---:|
| R9700 self | 0.000000184 | 0.00000127 | 100% | 10.95636 |
| A | 0.006486 | 0.16910 | 96.24% | 10.97902 |
| B | 0.006367 | 0.11147 | 96.30% | 10.96470 |

Both exceed NCK07 limits. Do not promote. All indices below start at zero.

1. Block 0 mixer inputs and GDP codes matched exactly in A and B. Of 384
   GDP scales, 24 differed, first on row 3. Relative L2 was 0.00000623.
2. On TP1, zeroing the other scale groups for each 640/640/256-column
   contribution, storing BF16 partials, summing in FP32 and rounding once
   more changed 37841 of 98304 outputs. Relative L2 was 0.002773. This
   reproduces drift on row 0 before any cross-device communication.
3. The actual TP3 partials differed from the corresponding masked TP1 replay
   in 28, 197 and 0 elements on ranks 0, 1 and 2 respectively. The earliest
   local mismatch was rank 1 row 4. The rank-ordered FP32 sum of these
   captured BF16 partials rounded to BF16 reproduced every reduced value on
   all three cards. Only 63 reduced values differed from the TP1 partition
   replay. The measured error against unsplit TP1 was 0.002773 before
   wide residual integration and 0.002571 after it in both layouts.
4. Across 28 routed layers, all ranks agreed on the selected IDs and order
   for all 896 sampled decisions. XTX and R9700 scores and weights differed
   slightly. At block 3 relative score L2 between ranks 0 and 2 was under
   0.00000018. The CPU sigmoid plus correction-bias ranking explained all
   selections. Versus TP1 the first changed membership appeared in block 3,
   row 2 in A and row 5 in B. A changed 428 sets, B changed 378.
   [Layer data](routes.csv) includes tenth-to-eleventh margins. The block 39
   pre-FFN residual error reached 0.09784 for A and 0.06737 for B.

The leading sample bounds the first error. It cannot establish a full-run
route distribution or rule out other causes later in the sequence.

See [SHA-256 fingerprints](trace.sha256) for the serial run. The forced
route intervention and overlap probes are separate experiments.

## 6900 XT map bootstrap

The 2 GiB helper on B selected 642 candidates, then timed out. The engine
published its first map at sublayer 5, while the helper waited for
sublayer 0. The worker now skips gaps with neither expert half present.
The check is global to the model, so even helpers without ownership in
a routed layer must consume its map. The original timeout remains for a
routed layer missing at runtime, including an unused draft.
