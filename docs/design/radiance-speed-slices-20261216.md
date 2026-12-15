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
| Qwen4 IQ8R layout window | tp2 on the XTX pair alone is the fastest layout: 13.65 ms, 141 tok/s, against 36.1 ms and 52.6 tok/s on one R9700 (2.7x decode, 2.4x prefill); tp3 14.35 ms; R9700 helper 13.71 ms at 1 GiB and 15.39 ms at 16 GiB | Qwen4 IQ8R design note, window results |

## The ordered slices

Ordered by expected gain per step (or per prompt for slice 4). Each names its input, its first harness-measurable piece and
its risk. "Home" is the existing plan item it would belong to.

### 1. The trunk dispatch chain (expected 0.5-1.5 ms a step, 3-6%; est.)

Input: the trunk is a chain of small, latency-bound dispatches, not a bandwidth or compute limit. Qwen4 `hc_read` is two
launches per call, about 42.6 us in the step against about 25 us replayed alone (floor about 6 us each plus launch), so about 18 us
a call of ordering and gaps, 80 calls a step: about 1.4 ms. Flash-Next has 96 launch boundaries; saving 5-10 us at each is
0.5-1.0 ms. A smaller hc down-product tile saves at most 4 us a call (3% of the step at most). Known weights of the next
layer are known without predicting anything, so they can be fetched during a wait; the gain is bounded by what the cache and
HBM give back.
First measurable piece: the dispatch-stamp split of the gaps between ops in one decode step (not done: the profile so far gives
op sums, not gaps), then one layer's real weights replayed cold against prefetched and ordered against fused, with a helper wait
present, measuring the pair's end-to-end latency (a cache-warm GEMM replay misleads). One window.
Risk: gains may relocate rather than disappear (cache thrash); a fusion cannot cross a helper dependency; the retune of
kernels that are already near their bound (hc_write at 83% of bandwidth) is closed.
Home: ENG01 (critical-path attribution), with the helper launch-chain part under VTP55.

### 2. The per-layer hand-off fixed cost (expected 1-2 ms a step on Flash-Next; est.; none for Qwen4)

Input: a layer in which a helper owns any expert pays publish, re-scatter, inject-prepare and inject every step, whether or not
a route reaches the helper. Measured on Qwen4 IQ8R: step time rises 52 us per touched layer on average (13.71, 14.21, 14.80,
15.39 ms at 3, 9, 18, 35 touched layers), with the helper's routes near zero. On Flash-Next the hand-off and wait is about 6.6 ms
a step. Layer-aware placement (concentrate a helper's experts in few layers, whole layers where possible; the design note exists
and keeps today's plan when no measured fixed cost is present) cuts the touched-layer count for the same bytes: for 16 GiB of
cold Qwen4 experts, 21 whole layers instead of 35, about 0.7 ms of the 1.7 ms.
Two related ideas with the same measurement: (a) a layer that has experts on a helper only for capacity, not for speed, could
stay unhanded when no expert of it is in the step's routes (a per-step test costs a decision on the critical path, so it needs
the same slope measurement first); (b) publish the layer's activation as soon as its hyper-connection read ends and commit the
routes afterwards, so the helper stages the input while the router runs; its gain is whatever lead the activation has over the
route decision, unmeasured, against an added fence.
First measurable piece: the slope of step time against the number of handed-off layers on Flash-Next (a layer mask, one window,
the same arm repeated), which gives the fixed cost F per layer there; the Qwen4 slope (52 us) is already in. Then the placement
in the experts unit harness on synthetic heat. For Qwen4 IQ8R the answer is simpler: do not ship a helper (the R9700 helper at 1
GiB is 0.06 ms slower than none and holds experts nobody routes to).
Risk: concentrating experts in few layers concentrates their routes there; the helper's service time in those layers rises (the
fit lines from #2963 give the per-route cost).
Home: RHP26 (layout planner) and RHP09 (placement), with ENG01 for the measurement.

### 3. Speculative depth and row budget (expected up to +3-5% tokens a second; est.)

Input: tokens per step is the multiplier: each +0.1 tokens a step is about +3.7% at Qwen4 IQ4R (2.71 tokens, 10.75 ms). Depth costs
about 0.36-0.4 ms a draft position and the gain falls: IQ4R depth 7 gave +0.10 tokens a step over depth 3 for four extra
positions, so depth 4 gives about +0.03 against about +0.07 needed to break even (a predicted loss; one Qwen4 IQ8R depth-4 arm is
queued to confirm). The better lever is a row budget chosen by measured per-position acceptance and by the unique expert bytes
the extra rows add: widen from 4 to 6 or 8 rows only where the next block is likely to pay; screening at a geometric
acceptance of 0.8 gives 2.95 tokens at four rows and 3.69 at six, so six rows pay while the extra step cost stays under about
3.2 ms for a 10% gain. Flash-Next speculation depth under policy ON is the existing open decision.
First measurable piece: per-position acceptance and the unique-expert union bytes from existing accepted-prefix captures, then
isolated 4/6/8-row replays of one layer and its worker; reject when extra accepted tokens per ms lose. Judge by ms per accepted
token, never ms a step alone (acceptance moves with placement and numerics).
Risk: extra rows activate more experts and push helpers out of their good latency class; branch verification for these state
forms is not proven; tree work was parked earlier with small benefit.
Home: ENG02 (Flash-Next depth), ENG20 (Qwen4 draft tokens).

### 4. Prefill speed (cold 27K TTFT)

Input: the prefill note's open levers, in its order: (1) stager copy slack, read-only from `/stats`; (2) engine pool up, tail down,
now partly done by the derived share and capped by the stager and by decode reads; (3) tail GEMM tile, 4-9% of TTFT, needs a
tail-owned capture and bit-identity hashes; (4) the no-tail layout as the bound; (5) time outside steps with a large pool (about
2 s, seen only on the non-shipped two-XTX layout, parked). Record every prefill finding here. The idle-card prefill ideas are
closed (below).
First measurable piece: lever (1), a `/stats` read around one cold prefill, no change.
Risk: lever (2) moves experts to the decode path; needs the decode A/B and the stored-plan gate.
Home: ENG01 for the measurement; a prefill item is proposed here and not opened.

### 5. Patch-dependence reductions (no speed; maintenance)

RUM26 (helpers on the engine's blocks), RUM32 (native libraries unpatched) and RUM42 (upstream seams for libr3d-bc): the
rad0002 hand-off patch changes on every bump; the work shrinks bump cost and the patch count, and moves step time by at
most about plus or minus 10 us a layer, unmeasured. Taken only when a slice above needs the seam or a bump forces it.
Home: RUM26, RUM32, RUM42 (patching-radiance-upstream).

## Parked (not closed; reason given)

| idea | reason |
|---|---|
| Multi-engine front end, session router, multi-session pipeline scheduler | owner direction, 2026-12-15. Evidence kept: two independent Qwen4 engines of four streams each gave 726 tok/s against 346 for one |
| Pipeline across cards for prefill (the R9700 takes about 12 of 40 layers as a stage over one prompt's chunks) | ideal 4.85 s to about 3.7 s (-23%); realistic -12 to -16% after tp2 scaling, attention growth and hops; needs layer ranges per rank in the plugin, a stage runner outside the engine's lockstep barrier pair, two steps in flight and a hop, well over 2,000 lines of engine and plugin code; under the 20% bar. Arithmetic: tp2 XTX 4.85 s over 13.2 chunks of 2048 and 40 layers is 9.2 ms per layer-chunk; the R9700 alone 11.5 s is 21.8 ms; balanced at about 12 layers, 14.2 chunk intervals of 0.262 s |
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
- Draft depth 7 and above: slower than 3 at IQ4R (12.19 against 10.76 ms for +0.10 tokens).
- Prefill: chunk size (4096 equals 2048; 8192 cannot start), hc_read/hc_write retune (ceiling 0.2-0.6 s of 9.2), skipping rows with no route (already shipped), dot4 tail kernel (not bit-identical).

## Plan consolidation, as proposed (no item changed here)

| slice | existing home | state |
|---|---|---|
| 1 trunk dispatch chain | ENG01 (+VTP55) | exists; scope text to be narrowed to the stamp split |
| 2 hand-off fixed cost | RHP26, RHP09, ENG01 | exist; RHP26 gets the measured F as input |
| 3 depth and row budget | ENG02, ENG20 | exist |
| 4 prefill | ENG01 plus one proposed item | proposed item not opened |
| 5 patch dependence | RUM26, RUM32, RUM42 | exist |

Everything else that touched Radiance speed in the plans is closed, superseded or parked as above; the earlier stage reports list
those dispositions.

## Not exercised

This list is a read of existing evidence and sources. No slice here was run by its author. Estimates carry their inputs; the gains
for slices 1, 2 (Flash-Next) and 3 are the ones to fix first by the first measurable piece named in each.
