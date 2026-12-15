# Radiance speed programme: the ordered slice list (2026-12-16)

Status: proposal for review. It replaces the scattered Radiance items with one ordered list. Nothing here opens, closes or
changes a plan item; existing item ids are named as the homes where a slice would live, and no new item is opened until
this list has been reviewed. Numbers marked (est.) are estimates with their inputs shown; everything else is a
measurement recorded in `docs/evidence` or in the notes this list cites.

## Programme

Speed and performance of **one engine**: single-stream decode and prefill, for Flash-Next and Qwen4. Not a multi-engine
programme (owner direction, 2026-12-15, restated 2026-12-16 for Qwen4 at 8-bit on three or four cards: "single-engine speed,
not multi-engine").

Where the time goes today (measured):

| model, layout | decode step | what it is made of |
|---|---|---|
| Flash-Next four-card (2090.26.0, tail share 25%) | 23.15 ms | trunk about 15 ms (about 310 us a layer of about 25 small dispatches, 48 layers); hand-off and wait about 6.6 ms (about 137 us a layer); the rest draft and sampling |
| Qwen4 IQ8R tp2 on the XTX pair, no helper | 13.65 ms (2.4 tokens a step) | about 266 us a layer; hyper-connection ops 29%, dense GEMMs 22%, expert GEMMs 20%, all-reduce about 10% (IQ4R profile, 40 layers) |
| Qwen4 IQ4R tp2 | 10.75 ms (2.71 tokens a step) | same split |

Prefill: Flash-Next cold 27K prompt 7.1-7.4 s (9.3 s before the derived tail share); Qwen4 IQ8R tp2 27K 4.85 s, 8k 1.43 s.

## Done in this programme

| slice | result | where |
|---|---|---|
| Derived tail budget (Flash-Next four-card) | cold 27K TTFT -22%, decode step -3.5% (23.98 to 23.15 ms), eight streams +6%; shipped as a seeded 25% share | tail-budget slice note; #2963, #2964, #2968 |
| Helper service-time totals | per-card fixed and per-route costs printed at helper exit; feeds the rule above for other layouts | #2963 |
| Qwen4 IQ8R layout window | tp2 on the XTX pair alone is the fastest layout: 13.56-13.67 ms, about 141-144 tok/s, 4 sessions of 262,144 tokens at no cost; against 36.1 ms and 52.6 tok/s on one R9700 (2.7x decode, 2.4x prefill); tp3 14.35 ms; R9700 helper 13.71 ms at 1 GiB and 15.39 ms at 16 GiB; depth 4 does not plan. Shipped as qwen4-tp2-xtx-iq8r | Qwen4 IQ8R design note, window results |

## The slices, in execution order

Order is by what must be measured first, not by the size of the estimate: the estimates below differ widely in how well
supported they are, and the cheapest measurements settle which later slices exist at all. Support is stated per slice.
"Home" is the existing plan item it would belong to.

Execution order: (1) free prefill measurements, (2) trunk dispatch attribution, (3) Qwen4 collective, (4) Flash-Next hand-off
measurement, (5) row-budget experiment. Patch-dependence reduction is maintenance, not a speed slice, and is listed after.

### 1. Prefill: free measurements first, then the levers in the prefill note's order

Input: the prefill note's open levers: (1) stager copy slack, read-only from `/stats` (`experts.staged_bytes`,
`experts.stage_copies`, `experts.stage_overflow`, `link.h2d_bytes` with the step counters); (2) engine pool up and tail down,
now partly done by the derived share and capped by the stager and by decode reads; (3) tail GEMM tile, 4-9% of TTFT, needs a
tail-owned capture and bit-identity hashes; (4) the **time outside engine steps** on the two-XTX layout (about 2.1 s of a 7.9-8.0 s
cold 27K prompt). Record every prefill finding here.
Not parked: the 2.1 s outside steps stays open even though that layout is not the shipped one, because the no-tail run is not a
reliable bound (7.9-8.0 s there against 7.3 s with the derived share, under different conditions) and the same time may exist
elsewhere with a large engine pool. Its first measure is the step-gap record already available with `--diagnose`.
First measurable piece: a `/stats` read and step-gap read around one cold prefill. No change, no new window beyond the run.
Support: the levers are measured pieces of a measured 7.1-7.4 s; their sizes (item 3: 4-9% of TTFT) are estimates.
Risk: lever (2) moves experts to the decode path; needs the decode A/B and the stored-plan gate.
Home: ENG01 for the measurement; a prefill item is proposed and not opened.

### 2. The trunk dispatch chain: attribute first, design after

Input: the trunk is a chain of small, latency-bound dispatches. Flash-Next trunk is about 15 ms of 23.15 (about 310 us a layer of about
25 dispatches, 48 layers); Qwen4 about 266 us a layer. Qwen4 `hc_read` is two launches, about 42.6 us in the step against about
25 us replayed alone, so about 18 us a call of ordering and gaps, 80 calls a step (about 1.4 ms, est.). Flash-Next has 96 launch
boundaries at 5-10 us (0.5-1.0 ms, est.). A smaller hc down-product tile saves at most 4 us a call (3% of the step at most).
Method: **measure before designing fusion.** First run the dispatch-stamp attribution over Flash-Next's real decode critical path
(the earlier stamps were removed and are being re-run), split into per-op device time and the gaps between ops. Only then, for the
gaps that are large and not helper waits, replay one layer's real weights cold against prefetched, ordered against fused, with a
helper wait present, measuring the pair's end-to-end latency (a cache-warm GEMM replay misleads).
Support: the sizes are estimates from two replays; the gap share on Flash-Next is not yet measured. Treat 0.5-1.5 ms as a bound to
test, not a forecast.
Risk: gains may relocate (cache thrash); a fusion cannot cross a helper dependency; retuning kernels near their bound (hc_write at 83%
of bandwidth) is closed.
Home: ENG01 (critical-path attribution), the helper launch-chain part under VTP55.

### 3. Qwen4 tensor-parallel collective (new, from review)

Input: on the unchanged two-XTX layout the all-reduce and its fused hyper-connection write are about 10-15% of the profiled step
(IQ8R, about 1.3 ms of 13.5 ms; 15% of op time in the 2090.3.0 per-op profile; the ranks exchange through pinned host memory because the
host has no peer-to-peer path, and rank 1 waits about 0.56 ms a step longer than rank 0). Two ways to take time: a faster collective
implementation, and overlapping the collective with independent work (work that does not read its result).
First measurable piece: collective latency per call in the step against the same call alone, then one overlap candidate in the
step, with full-step ms and numerical agreement (the collective is exact now; a changed reduction order changes numerics, so it is
gated by KL against the current placement with a same-configuration repeat as the noise floor).
Support: the share is measured; the recoverable part is not. The earlier fewer-collectives pricing (candidate A, 40 `ar_hc_write`
replaced by local writes) gave 0.5-0.65 ms for replicating the mixer, minus 0.4-1.0 ms of replicated compute: about zero net.
Risk: the host path is bandwidth-light but latency-bound; overlap needs independent work, which the dependency chain of one token
mostly lacks.
Home: ENG01 and the tp collective items (VTP36/VTP38 are 27B TP3; Qwen4 tp2 has no owning item, to be proposed).

### 4. The per-layer hand-off cost on Flash-Next

Input: a layer in which a helper owns any expert pays publish, re-scatter, inject-prepare and inject every step, whether or not a
route reaches the helper. Qwen4 IQ8R budget arms (1/4/8/16 GiB) rose 52 us a touched layer on average (13.71 to 15.39 ms as touched
layers grew 3 to 35) with the helper's routes near zero. That slope is an upper hint only: those arms also changed which experts the
helper owns, so the slope mixes layer count with ownership. On Flash-Next the hand-off and wait is about 6.6 ms a step.
Cheaper first decision, before any layer-mask arm: stamps plus the helper's route counters to split publish, scatter, prepare, inject
and the real helper wait on Flash-Next, and to compare layers with different route activity. Measure net service-time displacement
too: moving routes back to the engine has a cost, so a layer is dropped from hand-off only if the engine's added time is less than the
fixed cost saved.
Then, only if the split shows a large fixed part: layer-aware placement (concentrate a helper's experts in few layers; the design note
exists and keeps today's plan when no measured fixed cost is present), or the two-phase transport (publish the layer activation
when the hyper-connection read ends, commit the routes after).
Qwen4 IQ8R is settled: no helper ships (tp2 alone 13.56 ms at 262,144-token sessions).
Support: Flash-Next 1-2 ms is an estimate and the second weakest in this list (the slope above comes from arms that also changed
ownership).
Home: RHP26 (layout planner), RHP09 (placement), ENG01 for the measurement.

### 5. Row budget and speculative depth (experiment, sign unknown)

Input: tokens per step multiplies everything: each +0.1 tokens a step is about +3.7% at Qwen4 IQ4R. Depth costs about 0.36-0.4 ms a draft
position. Qwen4 IQ8R depth 4 does not plan (the measuring engine fails with 4 speculative tokens on this model), so depth 3 is the only
depth there. The idea left is a row budget chosen by measured per-position acceptance and the unique expert bytes the extra rows add.
Support: **least supported in this list.** The +3-5% figure assumed a geometric acceptance of 0.8 that was never measured; the
verification of extra rows for these state forms (delta-net and the draft path) is unproven; even the sign is unknown.
First measurable piece: same-prompt 4/6/8-row arms on Flash-Next recording per-position acceptance, unique expert routes, helper
latency and ms per accepted token (never ms a step alone, as acceptance moves with placement and numerics). Reject when extra
accepted tokens per ms lose.
Risk: extra rows activate more experts and push helpers out of their good latency class; tree work was parked earlier with small benefit.
Home: ENG02 (Flash-Next depth), ENG20 (Qwen4 draft tokens; depth beyond 3 closed for IQ8R).

### Maintenance (not a speed slice): patch-dependence reductions

RUM26 (helpers on the engine's blocks), RUM32 (native libraries unpatched) and RUM42 (upstream seams for libr3d-bc): the rad0002
hand-off patch changes on every bump; the work shrinks bump cost and the patch count and moves step time by at most about plus or
minus 10 us a layer, unmeasured. Taken only when a slice above needs the seam or a bump forces it.
Home: RUM26, RUM32, RUM42 (patching-radiance-upstream).

## Parked (not closed; reason given)

| idea | reason |
|---|---|
| Multi-engine front end, session router, multi-session pipeline scheduler | owner direction, 2026-12-15. Evidence kept: two independent Qwen4 engines of four streams each gave 726 tok/s against 346 for one |
| Pipeline across cards for prefill (the R9700 takes about 12 of 40 layers as a stage over one prompt's chunks) | ideal 4.85 s to about 3.7 s (-23%); realistic -12 to -16% after tp2 scaling, attention growth and hops; needs layer ranges per rank in the plugin, a stage runner outside the engine's lockstep barrier pair, two steps in flight and a hop, well over 2,000 lines of engine and plugin code; under the 20% bar. This is a cost-based parking on an estimate, not a closure by measurement. Arithmetic: tp2 XTX 4.85 s over 13.2 chunks of 2048 and 40 layers is 9.2 ms per layer-chunk; the R9700 alone 11.5 s is 21.8 ms; balanced at about 12 layers, 14.2 chunk intervals of 0.262 s |
| Intermediate-neuron striping of every expert across helpers | exact, but gross gain at most about 0.67 ms (removing the 14 us straggler spread over 48 layers), and it changes the one-owner contract |
| Moving long-context attention to the KV owner | a capacity layout, not a speed-up |
| Hybrid layer islands (whole layers on each engine card, a small banded spill helper) | needs a stage-aware owner map and the pipeline work above; the first screen is the byte-and-time solve, break-even needs the local FFN to cost at most about 75 us a layer more than today's hand-off per layer. Revisit only after slice 2's F is measured |
| Lookahead drafting (compute the next draft assuming full acceptance) | at most about 0.5 ms (3%), about a third of steps, large engine change |

## Closed ideas (measured or settled; do not reopen without a new measurement)

- More engine experts: more locally scattered experts did not shorten the Flash-Next step.
- Shorter context: did not shorten the step.
- tp3 on Qwen4: 17% slower at IQ4R (12.7 against 10.8 ms); at IQ8R 14.35 against 13.65 ms and 110 against 141 tok/s, lower acceptance too.
- A larger R9700 helper share on Qwen4 IQ8R: 13.71, 14.21, 14.80, 15.39 ms at 1/4/8/16 GiB; monotonically worse in decode and prefill (27K TTFT 4.94 to 5.85 s). The 6900 XT as a Qwen4 tail cannot start (its kernel for the activation quantiser is group 128 only; the layer needs 256).
- Single R9700 for Qwen4 IQ8R: 36.1 ms and 52.6 tok/s; the bar for "better than one card" is met by tp2.
- Layer sharding for a single stream (serial through stages, no overlap across a token's own dependency): estimated 22-25 ms against 23.7 ms, no gain.
- Execution of predicted next-layer experts from a guessed hidden activation: a wrong input is not fixed by a right expert id.
- Disaggregated prefill for one prompt: the R9700 prefill alone is 11.5 s against 4.85 s on the pair; it helps concurrent long prompts only, and is a two-engine mode.
- The drafter on an idle card: the next draft needs the previous step's verified tokens and hidden states, so it does not overlap and adds a hop.
- Decode pipeline stage on the R9700: a hand-off of at least 60 us a layer (2.4 ms a step) exceeds any single piece it could take.
- Qwen4 IQ8R draft depth 4: does not plan (measuring engine failure). Draft depth 7 and above: slower than 3 at IQ4R (12.19 against 10.76 ms for +0.10 tokens).
- Prefill: chunk size (4096 equals 2048; 8192 cannot start), hc_read/hc_write retune (ceiling 0.2-0.6 s of 9.2), skipping rows with no route (already shipped), dot4 tail kernel (not bit-identical).

## Plan consolidation, as proposed (no item changed here)

| slice | existing home | state |
|---|---|---|
| 1 prefill | ENG01 plus one proposed item | proposed item not opened |
| 2 trunk dispatch attribution | ENG01 (+VTP55) | exists; scope text narrowed to attribution first |
| 3 Qwen4 collective | ENG01 plus one proposed item (Qwen4 tp2 collective) | proposed item not opened |
| 4 Flash-Next hand-off | RHP26, RHP09, ENG01 | exist; RHP26 gets the measured fixed cost as input after the split |
| 5 row budget | ENG02, ENG20 | exist |
| maintenance | RUM26, RUM32, RUM42 | exist |

Everything else that touched Radiance speed in the plans is closed, superseded or parked as above; the earlier stage reports list
those dispositions.

## Not exercised

This list is a read of existing evidence and sources. No slice here was run by its author. Estimates carry their inputs; the gains
for slices 1, 2 (Flash-Next) and 3 are the ones to fix first by the first measurable piece named in each.
