# Nano deployment qualification

All device runs used the GPU lease. Evidence names refer to the manual
run directory `nck-profile`. The model is Nano 95B-A7B with the IQ8R
head, the original packed MXFP4 experts and MXFP8 expert inputs. Unless
specified, the tests use no draft and no helper.

## Managed resident comparison

Run `nck08-resident-01`, files `matched5.sha256`, `resq-ab`, `resq-32`
and `resq-quality`. BF16 KV, exact wire, 164/164/184 experts, GDP 10/10/4,
shared 1536/1536/1024, 2048-token chunk. A splits 6144/6144/0 dense
channels. B splits 4864/4864/2560. The client times 256 output tokens
per request, then sends cold token arrays of length 8190 and 32766 for
one output token each. Each throughput figure is a single observation.

| Arm in order | One tok/s | Four total tok/s | 8K first s | 32K first s | Mean KL | p99.9 KL | Top-1 match |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 60.10 | 158.19 | 3.476 | 14.013 | 0.006699 | 0.183892 | 96.26% |
| B | 61.33 | 153.87 | 3.858 | 14.024 | 0.006363 | 0.137988 | 96.20% |

Both missed all three gates against same-build TP1 on 7104 positions.
The limits are mean KL ≤ 0.00307, p99.9 ≤ 0.084 and top-1 ≥ 96.8%.
Cold A recovered all three facts at 32K. This retrieval pass cannot
establish logit equivalence. Keep deployment gated.

## Cache reader diagnostic

Scratch A with 164/164/184 experts. Compare `res164-pair-depth`,
`res164-pair-long` and `million164-pair-depth` to `fix164-pair-*`.
The latter includes the [masked reader correction](../2026-12-21-nck-decode/README.md).
One fresh owner per size, seed 20261221, 512 tokens reserved, zero
prompt cache hits. The facts at 10%, 50% and 90% had to appear together
in order. The engine reports time to first token and subsequent speed.
Generated lengths differ. Treat single measurements as diagnostics.

| Input | Cache | First s | Output tokens | Decode tok/s | Retrieval |
|---:|---|---:|---:|---:|---|
| 32256 | BF16 | 15.67 | 284 | 60.9 | pass |
| 32256 | BF16/I8 | 15.43 | 224 | 60.4 | pass |
| 261632 | BF16 | 130.11 | 228 | 56.0 | pass |
| 261632 | BF16/I8 | 129.24 | 371 | 55.9 | pass |
| 1048064 | BF16 | 596.26 | 272 | 46.8 | pass |
| 1048064 | BF16/I8 | 599.39 | 271 | 46.6 | pass |

The 1M prompts shared SHA-256
`7645ee773b7a045b996c0738cfdc4b96f92d6e4e8676390b42c53e7d65f434ba`.
Both stopped normally. Counters showed no preemption or overflow. No
rank staged, promoted or demoted an expert. On the R9700, BF16 paged
1048624 tokens in 9.04 GiB and BF16/I8 paged 1048640 in 7.16 GiB.
The extra 1.88 GiB did not improve single-session speed. Keep BF16 as
the single-session reference. Require both numerical checks and additional
completed sessions before treating mixed cache as a deployment win.

## Small expert decode validation

The first scratch dot2 prototype passed 112 selected libref cases per arm.
However, `dot164-pair-wall/first.json` ended at the token limit with no
answer. The fused path had omitted the nonnegative clamp before squaring.
Discard those timings. Reuse the existing `mx_relu2c_f32` function and
verify signed rows, finite products and the end-to-end answer before timing.
See the [operator procedure](../../guides/RADIANCE_EXTENSIONS.md#testing-a-small-expert-kernel).

## Additional controls

In `drift/routedMin`, all GDP, dense and shared channels ran on the
R9700. Each rank used a complete latent output projection. Moving 492
of 512 experts to the R9700 left the minimum ten on each XTX. Mean KL
was 0.006191, p99.9 0.123119 and top-1 95.93% over 7104 positions.
Concentrating these branches on the attention rank did not restore
agreement.

In `series-rep` both 154/154/204 arms repeated one first-token score
100 times. The visible token string was empty. Recheck with raw integer
IDs before claiming token identity.

The current TP3 implementation requires all 16 sparse attention heads
on rank 2. Replicated KV would need a gfx1100 attention implementation.
In `resq-ab` each rank reported 3.11 GiB of encoder weights pinned on the
host. The upstream tower option applies across ranks. There is no selector
for a tower on the R9700 alone. Keep RAM placement for text runs. Neither
copied-KV performance nor image latency was measured.

## Managed placement controls

Build `nck08-resident-01`, BF16, 154/154/204 experts, 262144 context,
four slots. Each row is one timing sample. The near-even arm uses 8/8/8
GDP, 4096/4096/4096 dense and 1280/1280/1536 shared. The remaining rows
use the original A or B dense split. GDP pair means 12/12/0, shared pair
means 2048/2048/0. Other channels keep the managed resident defaults above.
Only `series-big` changes the prefill chunk from 2048 to 4096.

| Trial | Dense | One tok/s | Four total tok/s | 8K first s | 32K first s |
|---|---|---:|---:|---:|---:|
| series-balanced | even | 61.84 | 165.80 | 3.444 | 13.894 |
| series-gdp | A | 59.72 | 162.54 | 3.361 | 13.532 |
| series-gdp | B | 60.02 | 162.25 | 3.365 | 13.584 |
| series-shared | A | 60.46 | 164.53 | 3.348 | 13.511 |
| series-shared | B | 60.48 | 164.81 | 3.352 | 13.521 |
| series-both | A | 59.52 | 161.87 | 3.321 | 13.404 |
| series-both | B | 59.67 | 162.96 | 3.328 | 13.413 |
| series-big | A | 60.53 | 164.72 | 3.354 | 13.553 |
| series-big | B | 60.86 | 165.48 | 3.373 | 13.597 |

The fastest cold prompt in this sample placed GDP and shared channels
on the XTX pair. That configuration had the slowest four-stream decode.
The even arm changes several variables. Retest after changing the expert
kernel before attributing any timing difference to a single split.

## Managed checks after the reader repair

Build `nck04-masked-02`, hashes in `matched6.sha256`. In `ids` both
154/154/204 arms produced token 34 for all 100 requests. Each had one
unique log probability, approximately −4.176e−9 for A and −3.931e−9
for B. This tests determinism within a layout.

In `c6-kl` at 164/164/184, A with mixed KV versus A with BF16 on the
same build had mean KL 0.005895, p99.9 0.102847 and top-1 96.59% over
7104 positions. All three missed the mixed thresholds (0.003, 0.08,
97%). PPL ratio was 0.99762. Keep BF16. In `c6-ab`, mixed A measured
59.77 single and 157.88 aggregate tok/s, B 59.89 and 156.31. The
managed 32K retrieval passed. In `c6-262144` the engine completed
generation but the owner failed its startup check and returned HTTP 503.
Exclude that run.

### Owner readiness

In `live5`, submitting four long prompts as soon as the engine listed
the model left the start canary queued. After 120 seconds the owner
aborted startup. All four prompts stopped before decode. Count zero
sessions. The client now waits for the native owner's running journal
state before polling the model endpoint. This leaves canary and runtime
guard checks enabled.

The 184/184/144 B short-pool reproducer in `room` used the managed
resident sources with the common budget correction linked separately.
At zero extra host pool it admitted 18136/18136/14171 MiB weights
and 12/12/77 MiB cache. All three mover reports recorded zero staged
bytes, promotions and demotions. This isolates the allocator from the
helper worker's separate first-expert check.

### First numerical differences

The first 32 rows of the first document in `layers` match exactly for
the embedding, initial residual and activation codes. The first
post-GDP residual before the dense FFN differs from TP1 at 51314
elements, relative L2 0.002571. All three TP3 ranks agree on those
values. The final hidden relative L2 reaches 0.07302. Changing TP1
alone to 1024-token chunks preserved every top choice (mean KL
0.00000018, `drift/chunk1024`).

In `originTap` the R9700 owns GDP, dense and shared projections, the
latent output projection is replicated and latent summation uses FP32.
With 204/204/104 experts the first observable residual difference moves
to block 4 and mean KL remains 0.005783. With 10/10/492 experts, the
R9700 input to block 5 still matches TP1 while both XTX cards differ.
Mean KL remains 0.005664. Moving the first difference later does not
establish model quality. These are instrumented diagnostics only.

## Two independent million-token sessions

Managed `nck04-masked-02`, BF16 A, 204/204/104 experts, draft off,
`--interleave 0`, no helper. The
[two-session candidate](../../../engines/radiance/configs/candidates/nemochonk-tp3-pair-2x1m.yaml)
matches the settings used by `dual6/1-pair-load` apart from the description
and dynamically selected port. The static owner explanation confirmed
the expected spans. The capacity result is independent of logit quality.

| Rank | Weights MiB | KV MiB |
|---|---:|---:|
| XTX 0 | 19952 | 23 |
| XTX 1 | 19952 | 23 |
| R9700 | 10540 | 18506 |

The engine exposed 2097248 tokens. Each synthetic request used 1047552
uncached prompt tokens and 1024 output tokens. They jointly filled at
1614.46 prompt tokens/s. First token p95 was 1297.71 s. The streams
overlapped for 26.74 s at 26.24 ms per decode step. The engine reported
35.4 and 38.2 output tokens/s respectively. Including the cold fill, 2048
output tokens took 1324.58 s. The client counted two completed sessions,
no preemption, streaming or overflow. All three movers recorded zero
promotions, demotions and staged transfers. This measures concurrent
capacity. The three-fact retrieval workload is a separate quality check.

## XTX small-step arithmetic

The initial widening by 1/256 left subnormal FP16 operands in the dot
instruction. Among 32512 finite input-product cases, 688 differed from
the scalar product. The largest absolute difference was 3.73e−9. All
normal inputs matched. Re-biasing normal codes and mapping the eight
smallest magnitudes to their exact FP16 values gave zero differences and
passed both signed projections. See `dotn/scaled.out` and `dotn/normal.out`.

A and B each passed 112 selected rank-local cases against libref, with
worst relative L2 1.155e−4. Each answered the one-digit check and stopped.
Scratch linkage, 164/164/184 experts, zero mover transfers, no draft.
Files `bench/dotn-*.md` and `dotn164-*-wall`.

| Dense | One tok/s | Four total tok/s | One ms/step | Four ms/step | 8K first s | 32K first s |
|---|---:|---:|---:|---:|---:|---:|
| A | 127.74 | 350.45 | 7.507 | 9.926 | 3.859 | 15.439 |
| B | 129.04 | 354.52 | 7.433 | 9.847 | 3.787 | 15.243 |

## Four live BF16 sessions at 262144

After the readiness correction, `live5b` completed with four separate
260096-token cold prompts and 2048 generated tokens per request. The
managed resident A build used 164/164/184 experts, interleave zero, no
draft and no helper. Four streams decoded simultaneously for 46.85 s.
Aggregate cold prompt rate was 2162.61 tok/s. First token p95 was
481.08 s. Decode steps averaged 25.76 ms, and the longest visible
gap was 1.97 s. Total wall time was 533.85 s. No preemption, spill
or overflow was recorded. Earlier clients waited while the remaining
prompts filled. For latency-sensitive clients also test busy chunks.

## Projection control

On the `singleTap` diagnostic, only the R9700 runs the final latent
projection. The peers supply zeros and take the same collective.
With 204/204/104 experts, mean KL was 0.005825 and top-1 96.27%.
With 10/10/492 experts the first observed mismatch in the 32-row
sample moved to block 8. Final hidden states agreed across ranks,
but differed from TP1 by relative L2 0.05339. Across the full corpus
mean KL was 0.005526, p99.9 0.123000 and top-1 96.58%. Neither
experiment qualifies.
