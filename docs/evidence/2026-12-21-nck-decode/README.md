# Nano decode, numerical controls and scheduling

Continuation of the [resident measurements](../2026-12-21-nck08-resident/README.md).
All device tests ran under agent leases. Local evidence lives under the
manual run directory `nck-profile`. Treat scratch linkage as diagnostic.
The original IQ8R head, MXFP4 experts and MXFP8 activations stay fixed.

## Why optimize the XTX expert path

Rank profiling on the 164/164/184 resident build, draft off. A precedes B.
The decode workload has 32 prompt tokens and 256 output tokens. Prefill has
8192 prompt tokens and one output token. The table sums fused up and down
device times, in milliseconds, from `tp-profile-split.py`. The last column
includes time waiting for peers. Profiling changes timings.

| Phase | Arm | Rank 0 total | Rank 0 expert pair | R9700 total | R9700 expert pair | R9700 collectives |
|---|---|---:|---:|---:|---:|---:|
| Decode | A | 4874 | 2363 | 4861 | 299 | 61.5% |
| Decode | B | 4924 | 2466 | 4908 | 275 | 61.5% |
| Prefill | A | 3783 | 1904 | 3787 | 142 | 88.9% |
| Prefill | B | 3813 | 1894 | 3817 | 142 | 88.5% |

See `rep164-pair-decode` (request sent directly to the observed owner port),
`rank164-three-decode`, `rank164-pair-prefill` and `rank164-three-prefill`.
A scratch rad-kbench declared TP3 rank 0 with peer initialization disabled
and ran only independent local operations. At 128 tokens both dense layouts
passed 112 selected cases each against libref, worst relative L2 1.155e-4.
There is no libref oracle for every operator. The additional 12-head case
was refused by that older architecture plugin. Keep it out of the pass count.

## Whole-model numerical comparisons

BF16, 204/204/104 experts, exact wire and 2048-token chunks. The reference
uses the R9700 alone, the same container and four documents (7104 positions).
The diagnostic changes one component at a time. Replica uses the complete
latent-to-hidden projection on each rank. The successive single-owner arms
move the named branch to the R9700. The shared pair uses 2048/2048/0.

| Run under drift/ | Mean KL | p99.9 KL | Top-1 match | PPL ratio |
|---|---:|---:|---:|---:|
| referenceSelf | 0.00000018 | 0.000001 | 100.0000% | 1.000000 |
| normalA | 0.00607687 | 0.112686 | 96.6779% | 0.999531 |
| normalB | 0.00643482 | 0.135840 | 95.9882% | 1.000539 |
| replicaA | 0.00617724 | 0.122680 | 96.4949% | 0.999279 |
| replicaB | 0.00630375 | 0.136423 | 95.9459% | 0.997217 |
| sharedPair | 0.00632016 | 0.128619 | 96.1993% | 1.001892 |
| sharedOne | 0.00618335 | 0.131226 | 96.1852% | 0.999472 |
| denseOne | 0.00626143 | 0.142732 | 96.2416% | 1.001110 |
| gdpOne | 0.00608422 | 0.117359 | 96.6779% | 0.999996 |
| gdpLocal | 0.00619303 | 0.139177 | 96.2979% | 0.999568 |
| gdpOnly | 0.00627567 | 0.123515 | 96.2697% | 0.999995 |

Only referenceSelf met all three limits of mean KL ≤ 0.00307, p99.9 ≤ 0.084
and top-1 ≥ 96.8%. The file names sharedOne, denseOne and gdpOne refer to
cumulative changes from replicaA. gdpLocal moves just GDP from normalA,
gdpOnly moves GDP plus shared from replicaA. Keeping these branches on one
card did not resolve the divergence. A 2/2/508 expert diagnostic failed
before scoring. The local MXFP4 launcher requires at least top-k experts,
so validate every rank at declaration, including peers.

## Scheduler and prefix reuse

The same four cold 32K requests as the resident comparison, 184 experts per
XTX and A. With `--busy-chunk 512 --interleave 1` all four overlapped for
39.57 s. Wall throughput including prefill was 64.12 tokens/s, p95 TTFT
56.10 s and the worst visible gap 0.74 s. Disabling interleaving reached
64.87 tokens/s but had a 1.89 s gap. See `gap184-pair-busy/live.jsonl`.

A separate `--reuse` test acknowledged cancellation after 0.105 s. The
replay and all four requests reused 28672 of 30208 shared prefix tokens.
They had distinct suffixes, 33.02 s of simultaneous decode, p95 TTFT 4.86 s
and 162.09 aggregate tokens/s. See `gap184-pair-reuse/live.jsonl`.
Exclude this result from cold throughput.

## Packed cache regression

The first 32K mixed run (`pack164-pair-short`) used 7.16 GiB on the R9700
for a 1M window. Generation repeated text for 512 tokens without returning
the facts. The sparse reader converted the full four-slot groups but two
masked load sites still read a BF16 row. That can read beyond a packed row.
The fix addresses all four sites individually. The regression test checks
both addressing modes in the applied source as well as exercising the reader.

## More experts on the R9700

Same grouped scratch kernel, per-rank allocator, BF16 4×262144, no helper or
draft, 2048-token chunks. All rows reported three active movers with zero
staging or migrations. Headroom is from the startup report. Use local runs
`rank{154,150}-{pair,three}-wall` and the previous `res164` control.

| Per XTX | R9700 | Dense | Single tok/s | Four tok/s | 8K s | 32K s | R9700 free GiB |
|---:|---:|---|---:|---:|---:|---:|---:|
| 154 | 204 | A | 62.34 | 165.13 | 3.638 | 14.619 | 2.47 |
| 154 | 204 | B | 62.61 | 164.99 | 3.652 | 14.705 | 2.40 |
| 150 | 212 | A | 62.60 | 167.88 | 3.635 | 14.592 | 1.78 |
| 150 | 212 | B | 62.77 | 168.03 | 3.646 | 14.705 | 1.71 |

Use 154 as the next comparison point for chunk and placement changes.
At 150, these diagnostic passes gave about 2% more aggregate throughput
and left about 700 MiB less R9700 room. Recheck placement when changing
the decode kernel. The 1M retrieval evidence covers 164 only.

## FP32 diagnostic

A scratch gather accumulated the weighted expert sum into FP32, reduced it
on the exact FP32 wire and cast to BF16 immediately before the latent norm.
Every rank selected 28 bands from the diagnostic library. The control was
the matching replicated projection above. Mean KL was 0.006234 on A,
0.006559 on B and 0.005785 with all dense, shared and GDP work on the
R9700. None met the mean limit. Keep the FP32 change out of serving.
See `acc/{replicaA,replicaB,gdpOne}.json` and rank receipts.

## Managed grouped control

Managed build plan `290e1dc385deca9209bc150daaaa368c` predates per-rank
sizing. At 204/204/104 with BF16, no draft, no helper and automatic pool
measurement, A reached 57.95 single and 143.37 aggregate tok/s. B reached
58.15 and 142.71. The earlier managed XTX path reached 19.03 and 33.26
on A and 19.05 and 32.96 on B. The measured host pool was zero in the
grouped trial and the KV pools were 322224 and 326304 tokens. See
`optq-ab/{1-pair-wall,2-three-wall}/control.jsonl` and `matchedO.sha256`.
