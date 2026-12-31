# Hy4.1-Flash draft projections on two XTXs (ENG37, HY01)

For interactive writing the two XTXs can share draft projections
inside the existing three-rank engine. Changing only that partition
did not beat the previous TP3 draft. For four or eight concurrent
writers the fastest configuration tested was the integrated engine
with drafting disabled. Keep this work in the lab.

## Aggregate tokens per second

| Arm | Writing 1 | Writing 4 | Writing 8 | Matched 1 | Matched 4 | Matched 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tp3 | 43.21 | 68.68 | 55.98 | 56.57 | 88.95 | 83.25 |
| helper | 44.35 | 62.23 | 94.36 | 63.18 | 77.73 | 108.80 |
| pair | 42.19 | 68.63 | 55.69 | 56.31 | 88.37 | 81.90 |
| w164 | 43.51 | 70.43 | 56.74 | 56.67 | 90.81 | 84.48 |
| w184 | 43.53 | 65.16 | 53.57 | 54.32 | 85.57 | 77.60 |
| off | 35.88 | 107.77 | 179.50 | 34.91 | 88.46 | 121.82 |

The three-card engine at the same 168/172/172 assignment gained
about 18% on single-client writing with the pair enabled versus off.
With four clients it accepted 36% of proposals but delivered only
68.63 tok/s against 107.77 off. At eight it delivered 55.69 against
179.50 off. Disabling drafting also let 655 more experts start in
VRAM. The comparison includes that capacity effect. At four clients
the matched transcription and writing tests give different rankings.
Use the workload that represents the intended service.

All six arms returned identical 128-token IDs across all 39 forced
requests. Of the 40 separate greedy probes, pair and off matched
tp3 on all 40. Changing expert ownership changed five answers
on w164 and two on w184. On one of those probes w164 began explaining
a sequence instead of continuing it. Only helper and w184 passed all
20 short answer checks. The other four returned `lueb` for a Python
slice expecting `lue`, including the original three-way draft.
Do not infer full model equivalence from the constrained test.

The R9700 had only about 195 MiB of sampled VRAM headroom on the
pair. Across all arms at least 87.83 GiB of system RAM was available
at each sample. No swap-out or OOM kills were observed.

## Where the work went

The fixed 44-step single-client trace (trial 1, one prefill and 43
decode steps) drops from 4,224 to 4,136 rank-zero all-reduce calls
when the two XTXs compute the small correction locally. The counters
drop from 210,319,360 to 210,296,832 bytes. Saving two small calls per
step removes only 22 KiB from this request. The trunk still spans
all three cards. Splitting the draft projections alone gave no
consistent throughput improvement.

The table below gives mean estimated GiB of nonresident expert
demand per matched four-client group over the three trials. The
width in the arm name is ownership per XTX per layer.

| Arm | R9700 | XTX 1 | XTX 2 | Aggregate tok/s, median |
| --- | ---: | ---: | ---: | ---: |
| pair | 0.55 | 3.29 | 3.48 | 88.37 |
| w164 | 2.06 | 2.54 | 2.69 | 90.81 |
| w184 | 0.01 | 4.86 | 5.31 | 85.57 |

The R9700 can lend idle pages from its 8.59 GiB KV pool to experts.
The XTXs have only 295,040 bytes of sequence state apiece. The
144/184/184 split came close to equalizing initial spill but left
almost all the request-time demand on the XTXs. Assigning 184
experts per layer to the R9700 made the peak per-card demand smaller
on these short prompts. The balance can change when the cache fills.

[W4 checks](w4.tsv) compare 1 through 8 rows at both projection sizes
on each XTX for each new kernel width. All 64 passed. Peak relative
L2 error was 0.001683 rounded up, under the 0.003 limit.

## What ran

These are Hy4.1-Flash lab builds at stock power on one host. See
[rebuild and probe instructions](../../../tools/lab/hy41/README.md#xtx-draft-projection-pair-eng37)
and the [earlier controls](../2026-12-31-hy41-adaptive/README.md).
All arms use the same RAM-resident FP8 Engram conversion, 512-token
chunks, eight slots, no host KV tier and one shared 1,048,576-token
INT8 pool. The R9700 owns the attention computation and pages.
This tests the allocation and short requests. The longest prefill
probe was 8,584 tokens. Full-window retrieval with these draft kernels
remains unverified.

* `tp3` is the previous three-rank engine with three-way draft
  projections. `pair` keeps that trunk, exact wire, P2P off and the
  168/172/172 whole-expert assignment per layer. Both use depth two.
  Only the R9700 computes draft attention. In the pair build each
  XTX takes 4,608 FFN channels and 60,416 vocabulary rows. Both
  evaluate the small correction bottleneck locally. Rank zero
  contributes zeros to the FFN sum and inert scores to candidate
  selection. All three ranks still exchange residuals and candidates.
  There is no separate two-rank communicator.
* `w164` and `w184` change the pair's ownership to 184/164/164
  and 144/184/184 with corresponding compact XTX W4 kernels.
  `off` uses the pair binary at 168/172/172 with proposal depth zero.
  These three-rank runs have no helper processes. The 6900 XT is
  idle. The expert tier can borrow unused KV capacity and change
  residency as requests run. The host weight pools include 1,536 MiB
  spare per spilling rank.
* `helper` repeats the dedicated four-card layout. The R9700 handles
  the entire trunk and draft and owns 3,035 experts. The two XTX
  helpers own 6,778 each and the 6900 XT helper takes the coldest
  4,401. This uses the trained heat order and combined handoff.
  The extra GPU and different placement make it a system comparison.
  Only `pair` versus `tp3` isolates the draft change.

## Checks and measurements

One isolated start per arm, in order tp3, helper, pair, w164, w184,
off. After readiness, run three garden writing prompts, 20 short
answer checks and 40 four-token probes. Next run the matched and
then the free writing clients, followed by the prefill probe. Use
the same port throughout. Each concurrency has three trials and
each client produces 128 tokens. Both client probes reject prompt
cache hits. The main rate is total generated tokens divided by
elapsed wall time for the group. Tables use the median of three
groups. No confidence interval or sustained service claim follows
from these short runs.

* [Clients](clients.tsv) records each group. Task `c` has a grammar
  forcing one transcription. Task `free` is greedy chat with thinking
  off and distinct project prompts. The digest covers the ordered
  per-request digests. [Writing](writing.tsv) is a separate
  single-client probe. Accepted/proposed counts include hybrid prompt
  lookup where active.
* [Quality](quality.tsv) gives each short answer check and first token.
  [Probes](probes.tsv) counts four-token answer matches against tp3 out
  of 40, and the number of short answers passed out of 20. These are
  checks for regressions, with limited coverage of model quality.
* [Traffic](traffic.tsv) contains per-rank counter changes around each
  matched group. Stream bytes estimate nonresident demand. All-reduce
  volume is logical payload. Neither measures PCIe bus utilization.
* [Placement](placement.tsv) contains the engine's initial allocation
  per rank, excluding helper workers. [Memory](memory.tsv) gives
  minimum sampled available RAM, system swap page deltas, peak combined
  Radiance process swap, OOM kill delta and minimum sampled spare VRAM
  per card. Sampling can miss short peaks.
