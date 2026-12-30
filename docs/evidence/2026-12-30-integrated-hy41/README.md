# Shared dense and whole-expert GPU trials

ENG33 and an early ENG37 diagnostic. No stock layout or installed binary
changed. See the [Qwen4 controls](../2026-12-30-integrated-qwen/README.md)
and [Hy4.1 1M reference](../2026-12-30-hy41-helpers/README.md).
Use [the Hy4.1 lab](../../../tools/lab/hy41/README.md) for rebuilds.
This is a scheduling study, outside release qualification.

## Hy4.1

32,768 i8 positions and a 512-token chunk, single client, stock power,
FP8 Engram in RAM, zero host KV, no drafter. Same converted model and
dedicated helper binary as the previous 1M comparison. Each arm starts
fresh, waits for a warmup and alternates three writing completions of
128 tokens with three 8,584–8,588-token prompts. See trials.tsv for
throughput, startup weight spill, system swap writes and minimum host
memory available. Quality and tool results are once per server, repeated
in each row. A short check is not a numerical parity test.

In the dedicated control the R9700 runs the trunk and three helpers run
experts. The other four-card cases put the R9700 first, use both XTXs
for dense work and whole experts in the same engine and retain a single
6900 XT helper. The R9700 owns all attention heads and the sparse and
sliding KV. Device KV bytes in the cold arm were 319,795,976 on the R9700
and 12,296 per XTX. Host weight pool reservation remains separate even
when every expert fits. Exact TP exchange through pinned host memory.
Live migration and speculative decoding are off. Prequeue and combine
are on for the 6900 XT. No independent helper process runs on an XTX.

The first owner control uses 104/204/204 experts per layer before helper
assignment. The balance control changes that to 168/172/172, with the
same common budget. Per-card sizing lets the R9700 exceed the XTX budget.
Cold changes the training seed to interleave each device's least visited
experts per layer. The 6900 XT takes 4,422 slots. Changing both placement
and budgeting took service from 1,895,426 routes in 22,784 requests to
576,654 routes in 21,136 requests over the full workload. Even an empty
route list can incur coordination. The per-card control separates the
effects.

W4A8 direct kernel checks compared against scalar products for 1–8 rows
and 1,536 or 3,072 output columns. Both XTXs ran the 172-expert variant.
One XTX also ran 204 and 512. See scalar.tsv for relative L2 errors.

## Qwen4 concurrent serving

Use [the Qwen4 lab](../../../tools/lab/integrated/README.md), IQ8R model
and stock power from the Qwen4 controls. Three DFlash2 proposals, hybrid
off, checkpoint draft window on. Eight sessions sharing 32,768 i8 tokens.
clients.py posts distinct requests together and measures wall time from
first dispatch to last response, including prefill. All replies used 128
tokens with zero cached prompt tokens. These garden prompts differ from
the [older production comparison](../2026-12-30-qwen4-three-cards/README.md).

| Arm | One client | Four clients | Eight clients |
|---|---:|---:|---:|
| eightref, TP2 native order | 205–218 | 483–561 | 650–659 |
| eightdown, TP2 shared up early | 205–218 | 490–517 | 635–662 |
| eighttp3, stock TP3 | 212–223 | 528–540 | 725–738 |

Aggregate tokens/s for two trials each. See qwen-clients.tsv. Against
eightref the reordered schedule matched 2/2, 3/8 and 0/16 exact messages
at 1, 4 and 8 clients. Two further repeats of the unchanged reference
in the same session (repeatref/1 vs repeatref/2) matched 2/2, 3/8 and
2/16. Hence concurrent text equality alone cannot distinguish a schedule
error from batching variation. This experiment does not prove numerical
parity. Keep native ordering. There is no clear throughput advantage.

qwen-receipts.tsv records the front end's observations for the 41 catalogue
entries. A dash means the feature has no observation here. The gate column
identifies the assigned stage. A reported state alone does not prove the
complete feature. a1 and b1 are the earlier TP3 and dedicated-helper arms.
actor2 embeds both workers, so the front reports no separate helpers while
the engine log has two prequeue-on records with 5,120 experts each.
down1 is the undrafted TP2 interleaved run.

## Placement and synchronisation

Median rates in tokens/s. Short answer counts are out of 20. The
three trained 168/172/172 cases below all answered the slice question
with lueb instead of lue. Each tool call returned PINE-492.

| Arm | Writing | Prompt | Short answers | Weight spill GiB |
|---|---:|---:|---:|---:|
| Dedicated helpers | 37.72 | 986.93 | 20 | 0.11 |
| Owner 104/204/204 | 10.92 | 231.73 | 20 | 5.99 |
| Balance 168/172/172 | 10.12 | 230.39 | 19 | 5.03 |
| Per-card, trained seed | 10.94 | 234.21 | 19 | 0 |
| Per-card, cold seed | 11.81 | 333.89 | 20 | 0 |
| Balance with early shared FFN | 10.79 | 232.58 | 19 | 5.03 |

The early schedule ran on all three ranks, with the startup message
for layer 1 at five rows. Native replay reported 184 unordered dispatches
out of 1,630 instead of 143. This counts permitted independence. It does
not measure simultaneous execution.

A separate per-card trained run enabled profile-ops. Use profile_report.py
with --steady, then aggregate across weight names by rank and operation.
There are 118 steps after subtracting the first report. Each has 84
all-reduces, 41 mailbox additions and 82 expert multiplies per rank.
See hy-ranks.tsv. Mean milliseconds per step in the instrumented stream
include waiting and imbalance. Ranks execute concurrently. These are
neither isolated PCIe times nor uninstrumented wall rates.

| Device | All-reduce | Mailbox add | Expert multiplies |
|---|---:|---:|---:|
| R9700 | 50.09 | 29.46 | 1.65 |
| XTX rank 1 | 78.22 | 13.59 | 2.69 |
| XTX rank 2 | 57.42 | 34.66 | 2.60 |

In a separate short screen without the 6900 XT helper, writing rates
were 30.73, 37.95 and 39.65 tokens/s. No intervening long prompts.
11.03 GiB of weights were initially in RAM. Across the session the movers
reported 975, 1,964 and 2,070 promotions with about 17 GiB transferred
to GPUs. This changes ownership and communication together, so the
difference cannot be attributed to one synchronization primitive.

## Helper controls

Disabling handoff.prequeue on the standalone two-XTX helper configuration
produced two prequeue-off receipts, zero prepared lanes, 5,120 experts
per card. Writing and code fell to 69.82 and 69.95 tokens/s from 104.43
and 104.27. Cold retrieval rose from 6.875 to 9.032 seconds. All 14
message texts matched. The short synthetic suite passed 19/20.

The 18 existing CPU component tests for reload, cancellation, route,
completion, replay, lane, combine, movement, generation and admission
passed. These protocol checks do not simulate losing an in-process GPU
during a live request.

With prequeue off, the two embedded workers in actor-off shared one
engine PID and reported zero prepared lanes. Against b-off the embedded
arm matched all 14 texts and all 20 sets of ordered first-token IDs with
zero log probability difference. Its writing rate was 69.38 tokens/s and
code 69.38. With prequeue on the corresponding [portable build](../2026-12-30-integrated-qwen/README.md)
reached 103.58 and 103.48. Moving workers in-process preserved the value
of prequeue but did not remove the mailbox.

Per device, run r3_route_compact_test and r3_ticket_replay_test with only
that GPU visible. All eight invocations passed. For 32 plays on two
logical ranks, joined mismatch counts were 0 on both XTXs, R9700 and
6900 XT. Deliberate missing joins gave 29, 29, 31 and 31 respectively.
The replay fixture uses HIP graphs. It cannot certify the engine's AQL
replay path or live cancellation.

## Additional Hy4.1 controls

The grid arm repeats per-card sizing with the Qwen4 TP3 exchange grid.
The three-rank two-shot trace changed from one piece to four from 262,144
elements, still one below. Writing reached 10.97 and prompt 234.53 tokens/s.
There is no clear gain. For localmatch remove the helper and handoff from
the same per-card control and keep the common three-trial prompt sequence.
The 32K median was 38.67 writing and 526.31 prompt, 19 short answers correct,
11.03 GiB of weights initially in RAM. Its higher decode rate than the
four-card TP3 variant comes with a change in ownership and cache warmth.

For the same no-helper trial at 1,048,576 i8 tokens, the initial automatic
measurement refused rank zero with a 2.85 GiB shortfall. The host1m arm
starts measurement with host-pool-mib 14336 in x-bigcherry.memory.
The second plan used 20,932 MiB per rank. Each XTX reclaimed 8,674 MiB for
weights as its KV pool fell to 1 MiB. This is a capacity and short-request
test only. No checkpoint restore or million-token prompt was attempted here.

For host1m the R9700 held 3,816 of 6,888 slots and each XTX 5,620 of
7,052 at startup. Weight spill was 20.18 GiB. System swap writes rose by
597.84 MiB during the run even though the monitored engine had zero
swapped pages and minimum available host RAM was 55.86 GiB. Keep this
arm out of production. Prompt throughput reached 567.08 and writing
37.81 tokens/s. There were 19 correct short answers and a successful
tool exchange. The earlier dedicated layout remains the full-length
reference.

## Qwen4 placement, queue ordering and local traffic

[Coverage by stage](coverage.md). qwen-arms.tsv uses the same short
writing, code and retrieval prompts as the TP2 controls. Writing and
code are median predicted tokens/s. matches counts identical message
content out of 14. quality counts correct synthetic answers out of 20.
The last four fields compare the answers and first-token log probabilities
to the indicated reference for those 20 questions. The delta considers
only the same token ID at the same top-five position. A dash indicates a
missing reference. b1, plain and a1 refer to the preceding Qwen4 evidence.

For TP3 use the 86/86/84 split on two XTXs and the R9700, in that order.
trinative1 uses split-phase identity order. tridown1 issues the shared
up projection early. triparallel1 overlaps the shared FFN on lane one.
The three matched all 14 response texts. Both reorders reproduced all
20 answer texts and all five first-token options with the same scores.
All three answered the loop question incorrectly. Moving more experts
to the R9700 in stock order changes the partition and the reduction.
rank112 uses 72/72/112 and rank160 uses 48/48/160. Do not attribute
changes in free-form text to a speed improvement.

qwen-sync.tsv aggregates three separate TP3 profile runs per the earlier
TP2 procedure. Each arm has one start, 536 steps. On each rank the
native TP3 profile recorded 40 router_gemm_topk_scatter, 40 moe_gather
and 81 all_reduce operations per step. A TP2 rank instead recorded 40
ar_gather_hc_write, 40 ar_hc_write and one all_reduce. The TP2 gather
is fused into the reduction. The composed HyperConn gather path excludes
three ranks. Local inputs go directly into device operators. There were
no expert mailbox operations on shared ranks. The operator table cannot
measure total bus bytes or exclude driver traffic.

For the 1M capacity arm we also tried host-system-reserve 0.37 instead
of 0.26. The writer refused to admit the layout with 16,588 MiB per rank
available and 19,396 required. No timings for that attempt. Keep the guard
and reconcile measured expert floors with the post-KV weight budgets
before another large-scale run. The larger accepted pool had about 41 GiB
of donor headroom. No swap-free claim follows from engine VmSwap alone.

## Rank-local execution

lane2 and lane3 select routed, with the graph-local gate/up, down and
scale vectors moved to separate tables. Each rank bound 128 slots at
TP2 and 86, 86, 84 respectively at TP3. The ordinary allocator still
owns the physical weights. Lane zero produces the routes, lane one
performs expert work for eligible short steps and lane zero consumes
the result after a join. No helper process or mailbox. Writing rates
of 124.85 at TP2 and 134.64 at TP3 were lower than the corresponding
native 140.00 and 147.06. Keep transfers local but avoid the extra
events when there is too little work to amortize them.

Both biased splits kept all weights resident. Against trinative1,
rank112 improved writing from 147.06 to 148.54 tokens/s and rank160
to 151.24. Cold retrieval regressed from 6,269 to 6,388 and 6,653 ms
respectively. Both matched 20 short answers and their winning tokens,
but only 2/14 longer replies. Changing the shard boundary also changes
floating-point accumulation. Attribution needs a per-layer numerical
comparison. Keep the original split for further queue comparisons.

The native instrumented TP3 arm spent 1.09 and 1.22 ms per step on
all-reduces on the XTXs, versus 4.16 on the R9700. Expert products
took 2.63, 2.58 and 0.53 ms respectively. The local gather took 0.36,
0.36 and 0.29 ms. These are unweighted per-step ratios of cumulative
device intervals. The rank skew motivates the ownership trials without
establishing which rank reached every barrier first.

inlined2 and inlined3 use the same table transfer with main-queue
ordering. Each rank logged its expected number of owned handles and
zero previous entries. The routed build predates this additional
diagnostic. Each inline run matched its routed counterpart on 14 texts,
20 short answer texts and all 20 first-token score sets. Queue ordering
removed 160 replay records per step while dispatch counts stayed fixed.

| Geometry | Routed records | Inline records | Dispatches | Inline writing | Inline code |
|---|---:|---:|---:|---:|---:|
| TP2 | 1,101 | 941 | 938 | 139.95 | 139.90 |
| TP3 | 1,143 | 983 | 980 | 147.07 | 146.50 |

This recovers stock performance within these trials. It does not
establish a speed gain over stock. Table transfer is a logical handoff.
The physical allocator, layer ownership and cross-rank communication
remain those of the engine. The fully independent expert pool, live
moves, restore and arbitrary per-role placement remain open.
