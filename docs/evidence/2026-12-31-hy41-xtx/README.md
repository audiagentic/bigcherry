# Hy4.1 grouped prompt kernels and device roles

ENG37 and HY01, 31 December 2026. The private four-device engine
outperformed the fresh external-worker control on prompt ingestion and
generation at all three loads. Keep the grouped kernel and four-part
exchange for further lab testing. No production defaults changed.

## Throughput

Input tokens/s at 1, 4 and 8 simultaneous clients. Each client sent a
distinct uncached prompt of about 1,478 tokens and requested one token.
The long column is a separate single-client engine measurement over
24,226 tokens of prose, code and prose. It divides total input by
summed prompt time.

| Arm | 1 | 4 | 8 | Long |
|---|---:|---:|---:|---:|
| External helpers | 924 | 1,032 | 1,062 | 969 |
| Previous engine | 669 | 720 | 721 | 698 |
| Grouped XTX kernel | 1,935 | 2,108 | 2,085 | 1,667 |
| Grouped and tuned exchange | 2,093 | 2,245 | 2,242 | 1,825 |

Aggregate generated tokens/s for free writing, including prompt time.
Each client requested 128 tokens. The last three columns are median
per-request engine decode rates after the first token.

| Arm | 1 | 4 | 8 | Decode 1 | Decode 4 | Decode 8 |
|---|---:|---:|---:|---:|---:|---:|
| External helpers | 33.57 | 43.76 | 79.79 | 37.08 | 11.70 | 10.76 |
| Previous engine | 37.15 | 107.52 | 172.03 | 41.03 | 32.02 | 25.46 |
| Grouped XTX kernel | 39.83 | 121.03 | 192.33 | 40.92 | 31.89 | 25.50 |
| Grouped and tuned exchange | 40.09 | 121.37 | 193.29 | 41.16 | 32.06 | 25.65 |

The tuned run's median eight-client writing time to first token fell
from 979 to 348 ms versus the previous engine. Most of the generation
gain over that engine came from faster prompts. Differences below 1%
in steady decode are too small to call. Each arm used one fresh start,
with three groups per load. Aggregate rates use the median across
groups and wall time to the last reply. The per-request medians pool
all clients across those groups. These are short workloads.

## Where the time went

Separate instrumented 8,584-token prompt, milliseconds by logical
tensor rank, after subtracting earlier work. Products combine 369 gate/up
and 369 down calls. All-reduce covers 756 calls per rank including waits.
Work overlaps across cards. Summing the columns would double count time.

| Configuration | R9700 products | XTX products | R9700 all-reduce | XTX all-reduce |
|---|---:|---:|---:|---:|
| [Earlier profile](../2026-12-31-hy41-prefill/ops.tsv) | 1,446 | 8,127 / 7,960 | 8,815 | 3,373 / 3,595 |
| [Grouped](matrixprofile.tsv) | 1,422 | 603 / 584 | 1,850 | 3,959 / 4,031 |
| [Grouped and tuned](fourprofile.tsv) | 1,421 | 605 / 586 | 1,388 | 3,686 / 3,699 |

The XTX pair now finishes its local products earlier and spends more
time inside collectives. The R9700 still handles attention. The fourth
device has no tensor rank and does not appear in these collective times.

## Controls and limits

Follow the [lab procedure](../../../tools/lab/hy41/README.md#grouped-expert-prefill-on-the-xtx-pair).
The arms in order are `helper`, `control`, `matrix` and `fourfast`.
They use the [previous controls](../2026-12-31-hy41-prefill/README.md),
stock power, FP8 Engram in pinned RAM, INT8 KV with 1,048,576 positions
on the R9700, eight client slots, no drafting, 1,024-row batches and
host KV off. These runs allocate the pool and do not fill it.
The engine runs use a 168/172/172 split with 34/39/39 cold experts per
layer on the fourth device, prequeue and pre-summing. Tensor exchange
uses the exact host path. The final tuning pin changes the all-reduce
schedule. The prompt kernel leaves the one-to-eight-row decode path
unchanged.

Both XTXs passed the [projection checks](device.tsv) against the
reference on empty, skewed, partial and full route sets. All four arms
passed 20/20 short questions. Greedy answers matched the previous
engine on 33/40 for helpers and 35/40 for each grouped arm. This is
not a bitwise-equivalence result. Minimum sampled free VRAM reached
172 MiB on the 6900 XT. No observed swap-out or OOM kill occurred.

[Summary](summary.tsv), [groups](groups.tsv), [decode](decode.tsv),
[long prompts](prompts.tsv), [checks](checks.tsv), [memory](memory.tsv),
[raw file identities](receipts.tsv), [manifest](manifest.json).

## Configured roles and RAM cache

After the timing comparison the private launcher and plugin changed
to take physical ordinals from the device map. With the same tuned
settings and **4,096 MiB** of host KV, the new build (`fourram4`)
reached 1,828 long-prompt tokens/s and 2,096 / 2,243 / 2,249 input
tokens/s at 1 / 4 / 8 clients. Writing delivered 40.10 / 121.26 /
194.76 total tokens/s, and 41.17 / 32.11 / 25.67 per client after the
first token. It passed 20/20 checks, with 35/40 greedy matches. At
least 83.96 GiB of system memory remained available in samples. The
automatic tier (`fourram`) had requested 10,254 MiB after sizing, and
startup refused because pinned Engram and remaining allocations would
have cut into the reserved 49.02 GiB. The smaller budget keeps this
reserve intact.

Both the full run and the separate capped probe reported a live host
tier with method `overlap`. For `fourrestore` the earlier tuned build
used the Gate E restore probe with a 16,384-token cap and 4,096 MiB in
RAM. After unrelated conversations exceeded device capacity, the
first question returned the expected word and reused 4,096 tokens,
all restored from RAM. Zero reclaim waits and zero failures. The
full run had no restores. Eviction at a full million remains untested.

[Standalone rotation](roles.tsv) placed each physical card in the
expert role in turn. The 6900 XT acted as producer for both XTXs
and the R9700. Each direction passed both integer projection widths,
prompt gather, spill and inverse, a prequeued stream, weighted return
and 1,000 batches under changing simulated KV pressure. The ISA-specific
signed dot instruction differs between builds. Device roles follow
the map in all cases.

[Qwen4](qwen4.tsv) used the [ENG32 embedded workers](../2026-12-30-integrated-qwen/README.md)
with the same mask checker in complete mode, IQ8R, 32K INT8 KV,
one client, no drafting, flat heat and stock power. Each test used
one live engine PID, two prequeued workers and two clean worker exits.
Both returned 246 for 123 + 123. Each missed one different question
in the 20-case suite. These tests exercise role selection and request
execution. Qwen4 uses its own expert kernels.

* R9700 tensor rank, two XTX expert devices, 5,120 slots each.
* XTX TP2, R9700 head with 10,017 slots and 6900 XT tail with 223.
* Swapping the second XTX and 6900 XT was refused by the stock roles
  in `archs.yaml`. A private configuration adding the engine role and
  RDNA2 engine plugins then failed with `gfx1030 has no exchange library`.
  The standalone route tests do not establish full TP support.

## Draft placement and concurrency

For the [draft trials](../../../tools/lab/hy41/README.md#single-client-draft-placement-on-four-devices)
the fourth card held 20 / 46 / 46 cold experts per layer. Both XTXs
pinned their 126 remaining experts per layer. Rank zero used its normal
heat mover. The first build with 44 cold copies per XTX could not
pin 35 of the required 5,248 weights on one XTX with the split draft.
With a local draft, rank zero lacked 146 slots to pin 80 per layer.
Those starts were refused. A stale scheduler object also rejected
draft requests in an incremental build. We relinked with the lab
batch implementation and checked actual proposals. One pilot's harness
repeated a prompt after the measured groups and overwrote its timing.
Only fresh complete runs enter the tables.

Both draft builds retain attention, draft history and the 1M INT8
pool on rank zero. TP2 divides the draft feed-forward and vocabulary
projections equally between the XTXs. The local version keeps all
draft blocks and the head on the R9700. Both use the same three-rank
main model, fourth expert device, RAM Engram, 1,024-row prompt kernel,
tuned exchange and zero host KV. Depth zero uses the TP2 build.
The drafter runs when at most one sequence decodes. A group can still
propose a few tokens while filling or draining. No dedicated helper
process ran in these trials.

[Writing and step times](draft.tsv) pool request-reported counts over
three trials per load. The mean time per decode step comes from engine
counter deltas and includes verification. [Draft positions](positions.tsv)
use engine counters for just the single-client writing trials. Reaching
a later slot requires accepting the previous one. Counts can differ from
request totals at the output limit. The gated step count is for the
entire workload including concurrent groups and repeats on each row.

The identical 20 / 46 / 46 placement with the drafter disabled
(`fourwidefixedpair0`) delivered 40.44 / 123.22 / 189.55 tokens/s.
The local and split two-token builds delivered 51.26 / 123.40 /
187.65 and 51.33 / 122.33 / 185.71 respectively. Both accepted
165 of 436 single-client proposals, using 217 decode steps against
381 in the control. The step cost rose from 24.27 ms to 32.81 ms
locally and 32.51 ms split. The net single-client gain was 27%
in both cases. Across 4 and 8 clients the concurrency gate prevented
most proposals.

These three runs all missed the same Python slice (`lueb` for
`lue`). Both draft placements gave the same 40 short greedy answers,
38 matching this depth-zero run. Only four of their 39 long writing
responses had identical text hashes. Generation speed here measures
free writing, without forcing a common continuation. The local build
also cost more prompt time. On the long workload it delivered 1,343
input tokens/s against 1,470 split and 1,544 without drafting.

Depth four on TP2 (`fourwidehigherpair4`) raised the single-client
accepted count from 165 to 173 for 844 proposals instead of 436.
Of 210 steps, 45 reached the third slot and only nine accepted the
fourth. Seven fewer steps could not offset 37.08 ms per step. Writing
fell to 47.80 tokens/s. Keep the shorter block for interactive trials.

### Keep two settings for further tests

* For long prompts or several active clients prefer `fourram4`.
  At eight clients it wrote 194.76 tokens/s in aggregate. It has the
  smaller cold bank on the two projection ranks, 80 pinned per layer
  on the attention rank and 4 GiB of overlap cache. The almost identical
  rates with host KV off suggest no measurable penalty on this short load.
* For interactive writing try `fourwideanchorpair2`. This is the same
  split draft at depth two with the owner pinning restored. The engine
  confirmed 3,280 resident experts on the R9700. The short check rose
  to 20/20 and long prompt speed to 1,694 tokens/s. Free writing reached
  49.91 / 117.73 / 181.90 tokens/s. Single-client requests accepted
  154 of 458 proposals. The unpinned owner had the higher median rate,
  but it missed a question. No arm here combines drafting with host KV.

The small test sets and changed greedy continuations limit these
conclusions. Keep both settings experimental until pressure, longer
generation and accuracy tests cover the target workload.
