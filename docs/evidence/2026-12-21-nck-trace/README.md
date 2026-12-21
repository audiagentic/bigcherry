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
