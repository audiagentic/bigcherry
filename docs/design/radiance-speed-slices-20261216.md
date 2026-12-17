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

Execution order: (1) free prefill measurements, (2) trunk dispatch attribution, (3) Qwen4 expert GEMM and collective, (4) Flash-Next hand-off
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

Measured 2026-12-16 (Flash-Next decode, one stamped pass of 1,441 dispatches, 26.5 ms): `gemm_i8_kpar` 216 calls, 5.48 ms (20.7%):
2.91 GB of weights a step (36 delta-net layers x 4 calls + 12 attention layers x 6) is about 530 GB/s on the R9700, whose peak is
640 GB/s: 83%. The trunk gemms are at the ceiling; nothing is recoverable there. The hand-off chain (route_mark 17, publish 34,
add_wait 100, add_rows 38 us) is 34% of the step and is slow kernels, not launch gaps (about 3.5 us between kernels, 0.7 ms of
gaps in all). The helper wait is a floor: small-lane helper service is about 130 us on the XTX helpers and 142 us on the tail, so
the share is not the decode lever. Candidates, bit-identical by construction: issue all of `mailbox_add_rows_kernel`'s host-plane
reads of a thread up front (the 10 column iterations are serial link round trips); move the memsets and `mailbox_inverse` ahead
of the wait. Both are tested by a card microbench first; no component change before it shows 0.5 ms or more.

**The Flash-Next decode lever found (2026-12-16): the engine's single-block, link-latency kernels.** The hand-off chain (route_mark,
publish, add_wait, add_rows) is 9.0 ms of the 26.5 ms stamped step, and its kernels run as one block on a card of dozens of compute
units, so their time is serial work and serial host-link round trips, not bytes or launch gaps. First measured case, the merge
(`mailbox_add_rows_kernel`, bench `mailbox_add_rows_bench.hip`, gfx1201, mapped as the engine maps its segment): 31 us of its 33-52 us is the
kernel's own serial column loop and about 19 us the link reads; issuing the link reads up front is no faster (refuted); splitting each
token's columns over blocks (bit-identical, proved word for word over 512 cases) takes one row from 33.6 to 7.6 us with no helper rows,
52.2 to 10.4 us with three helpers and 36.7 to 12.7 us combined, four rows 51.4 to 14.3 us, eight rows 50.0 to 23.2 us: expected
1.2-1.9 ms a step on Flash-Next and the same order on Qwen4 rows 1-4. Shipped as PR 2977. Next in the same family (read from source,
not yet benched): `route_mark` (about 3-4 serial link round trips per helper: one wave a helper) and `publish` (one system fence per
helper: one fence for all headers, one routes pass), 0.5 and 0.7 ms a step expected, route_mark only on layouts with three helpers.

### 3. Qwen4 expert GEMM and the tensor-parallel collective (priority 1 for Qwen4)

Measured 2026-12-16 (IQ8R, whole-expert tp2, 12 stamped decode passes, completion-advance attribution): experts 5.98 ms of a
13.65 ms step (41.5%): `moe_gemm_q` 4.24 ms (106 us a call), `moe_down_dec` 1.74 ms (43.6 us); the all-reduce lives in the fused
`ar_gather_hc_write` 1.31 ms + `ar_hc_write` 0.41 ms = 1.72 ms (11.9%).

**3a. Expert GEMM (the largest single item).** An expert has 3 x 2048 x 512 weights, about 3.2 MB at IQ8R (gate+up 2.1 MB, down
1.07 MB). Per rank with 128 experts each, 4 verify rows touch about 12.6 unique experts (simulated from the stored heat with
independent draws, so an upper bound; 4.0 / 7.3 / 12.6 / 20.1 at 1 / 2 / 4 / 8 rows). That is 26 MB for gate+up in 106 us:
about 250 GB/s, against 700-760 GB/s for the dense GEMMs on the same card. `rad-kbench` (2026-12-11 evidence) gives the same
per-expert time (7.4-8.8 us for 2.1 MB), so the engine adds nothing to the kernel's own speed. That evidence compared the byte
count with a factor of two too many (N=1024 is already gate+up) and concluded 70-80% of the ceiling; corrected it is 30-40%.
If the kernel reached 600 GB/s the two kernels would drop from 5.98 ms to about 2.6 ms; the realistic range is 2-3.4 ms (15-25%
of the step). Hypothesis for the gap, untested: the decode instantiation is 16 rows x 64 columns with the whole K per
workgroup, so 8 experts give 128 workgroups for 96 compute units and each streams 131 KB serially: latency-bound, not
byte-bound. Variants: split-K, narrower column tiles. Upstream's notes measured other tiles slower, and a new instantiation is an
engine patch on `r4d_moe.hip`; Decision 2026-12-16: the variants are built in our own kernel library
(ahead of the native one; the upstream file is not edited), in this order: (a) narrower column tiles or more workgroups per expert
(each output keeps its K order, so bit-identical by construction, proved with output hashes over the kbench cases), (b) more loads in
flight per workgroup (same math order), (c) split-K only if a gap remains, as a numerics change under a KL gate. One window: baseline
and variants interleaved (ABBA), M 1/2/4/8, GB/s with the corrected byte count.
First measurable piece: `rad-kbench --op moe_gemm_q --op moe_down` at M 1/2/4/8, one XTX, about 5 minutes (command in
`docs/evidence/2026-12-11-qwen4-kbench-rows/run.sh`), reporting GB/s with the corrected byte count and time against unique
experts. Not yet known: the real unique-expert count (no counter exposes it; a per-step counter would be a small engine patch).

**3a result (2026-12-16, load-pattern bench `tools/lab/radiance/expert-stream-bench.hip`, one XTX, cold random experts):** with the
real kernel's load pattern (16 passes of 64 rows x 128 bytes at the weight's 2 KB row pitch, one pass of loads in flight, LDS store
and two barriers) the bench reaches 300-350 GB/s at 8-32 experts, matching the real kernel's ~250 GB/s. Deeper prefetch (2 or 4
passes) changes nothing, 32 columns a block is no better, and the same loads over a block-contiguous layout (each 64-row x
128-byte pass contiguous) run at the streaming ceiling, 900-960 GB/s. So the limiter is the row-major weight layout, not
prefetch depth or tile width; variants (a) and (b) above are closed. Slice 1 for Qwen4 is a tiled expert layout: the layout hook
and a new row in our library (no vendor edit), the bytes and the math order unchanged, so output hashes must be equal. Potential
about 3.9 ms of 13.65 ms if the gain carries to the engine (not yet measured there). Flash-Next's W4NL64 expert rows keep
row-major rows with the nibbles permuted inside a row, so the same pitch problem may apply; to be sized from stamps.
Publish (hand-off) ablation, same day: of publish's 27-30 us, the three system fences take about 8, the Request field stores 5,
the routes pass 3.5, activation staging 0.5-4 (grows with rows), about 10 fixed: no single piece is large; closed.

**3a shipped (2026-12-16, PR "store Qwen4 IQ8R int8 expert weights in 64x128 tiles"):** `moe_gemm_i8a8_bc` reads the int8 expert codes in
64-row x 128-byte tiles (layout hooks and kernel loads from one header, no flag, row-major replaced). `rad-kbench -m` on the container, same
home, only `libr3d-bc.so` differing: 20 cases identical (verdict, rel_l2); gate+up 2.5-3.2x and down 1.5-1.7x faster at M 2-8, 0.69-0.92 of the
time at prefill sizes (evidence `docs/evidence/2026-12-16-qwen4-tiled-expert-layout`). The engine step time is confirmed from the first release
that carries it. Resources: decode instantiation 158 to 162 VGPRs, same occupancy, no spill.
Closed: variants (a) narrower tiles and (b) deeper prefetch for the gate+up shape (no effect on the bench; deeper prefetch alone would also lift
the down shape, not needed once tiled reaches the ceiling); split-K is not needed. Flash-Next's W4NL64 expert rows are not stride-limited: row-major
1280-byte gate+up rows read 64 bytes a pass already run at about 90% of the streaming ceiling (823-893 GB/s against 817-1028), and the 320-byte
down rows likewise, so tiling them gains little (902-1003 tiled). The 2 KB-class stride is specific to the int8 128-byte-pass layout. The 27B GEMMs
and libr2d-bc's row (not in the Qwen4 kernel list) are untested for the same stride.

**Parked: the hc read chain (2026-12-16).** `hc_read_g_down` (Qwen4 decode, n 2048, hc 4, lowrank 256) already runs 68 workgroups a row group
(17 tiles x 4 sub-streams), and a stream bench of one 2.1 MB weight (`tools/lab/radiance/wg-stream-bench.hip`) shows 64 workgroups reach 4.7 us
against a 4.5 us launch floor, so grid width is not the cost. The 14 us the engine stamps is a dependent chain after the chain wait: load h, sum of
squares, wave reduce and an LDS round trip for the scale, normalise into LDS, WMMA dots, partials to scratch, a ticket counter, and the last block
of a tile sums the four partials. Shortening it (statistics earlier, fewer barriers, a different finisher) risks the accumulation order, so each
step needs its own identity check; worth 0.3 to 0.8 ms at most. `hc_up_w` (16 workgroups, 5.7 us at the stream bench against 13 us stamped) is
the same kind of chain. Parked until a stamped per-phase timing exists.

**3b. Collective.** 16 KB per layer per rank is under 1 us of bytes, so it is latency. About 43 us a layer measured against a
two-hop host exchange bound of 10-15 us plus 7-10 us of fused gather and hc write: 0.6-0.8 ms recoverable (4-6%), not first.
Dependency chain: the next layer's hc_read, router and norm all read this output, so there is no independent work to overlap (the
weight prefetch, 80 calls of 3.5 us, is the only independent work and is already issued). Overlap is closed on this argument.
Rank skew: with both ranks drawn from the stored rank-0 heat, the larger rank has 12% more unique experts than the mean at 4
rows (about 0.6 ms of the expert time); this is per-step random and no static placement removes it. The stored heat covers
experts 0-127 only (recorded as rank 0), so any systematic skew is unknown until a rank-1 heat exists. A balanced assignment is
not expressible today (`expert-split` takes contiguous per-rank counts), and would need an owner map in rad0101. Decision: rank skew is
closed by sizing (per-step random, no static fix, rank-1 heat missing, no patch on this evidence); no unique-expert counter patch
now, the simulated bound stands.
Support: the share is measured; the recoverable part is an estimate.
Home: ENG01 and a proposed Qwen4 expert-GEMM item (not opened).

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
- Qwen4 with the R9700 as the single engine rank and the two XTX cards as remote-expert helpers (the Flash-Next layout), checked in the source and on existing numbers, not run. Two blockers. First, the format gate: the XTX architecture lists no IQ8R expert format and the 6900 XT lists no IQR, so the one container that does not fit the R9700 (IQ8R, 58 GB) cannot be served by the XTX helpers. Second, the arithmetic: IQ4R experts (15.2 GiB) already sit whole on the R9700 (11.3 ms a step against 10.8 on the pair), so helpers could only add cost; at IQ8R about 22 GiB would stay local and 60% go remote, saving at most 60% of the expert GEMM time (about 1.3 ms of 2.2) while every one of the 40 layers pays the hand-off chain (about 137 us a layer in Flash-Next, about 5.5 ms), for roughly 15 to 16 ms against 11.0 on the XTX pair. The pair already holds four 262,144-token sessions, so there is no capacity gain either.
- Execution of predicted next-layer experts from a guessed hidden activation: a wrong input is not fixed by a right expert id.
- Disaggregated prefill for one prompt: the R9700 prefill alone is 11.5 s against 4.85 s on the pair; it helps concurrent long prompts only, and is a two-engine mode.
- The drafter on an idle card: the next draft needs the previous step's verified tokens and hidden states, so it does not overlap and adds a hop.
- Decode pipeline stage on the R9700: a hand-off of at least 60 us a layer (2.4 ms a step) exceeds any single piece it could take.
- Qwen4 IQ8R draft depth 4: does not plan (measuring engine failure). Draft depth 7 and above: slower than 3 at IQ4R (12.19 against 10.76 ms for +0.10 tokens).
- Qwen4 hc_read/hc_write_read from stock libr3d instead of libr3d-bc's rows (PR 3004, closed): kbench on 2090.27.1 had stock faster at decode M 1-4 (3-6 us a call), M 64 and M 512, ours faster at M 128. The wire-exact KL gate against the shipped-kernel reference (8,240 positions, 2090.27.2, same engine and yaml, candidate = stock rows through a multi-home overlay) failed: KL mean 0.0191, top-1 0.938 (-6.2 points), ppl +0.13%, repeatable run to run. Both row families sit at rel_l2 1.3e-2 from the reference kernel, so the test cannot say which is closer to the truth, and no unquantised end-to-end reference exists for this model. A 0.019 shift is not worth a 0.3-0.5 ms decode gain; the rows stay.
- Prefill: chunk size (4096 equals 2048; 8192 cannot start), hc_read/hc_write retune (ceiling 0.2-0.6 s of 9.2), skipping rows with no route (already shipped), dot4 tail kernel (not bit-identical).
- `gemm_nt_q_multi` on gfx11 (done, PR 3144): gfx11 ranks load libr3d-bc, which had no multi row at any group, so the blocks' fused q/k/v form never resolved there. A 128-group row (libr4d's own entry) now serves it: 27B Q8 on the two XTX ranks, decode 22.46/22.37 (installed 2090.30.9) against 22.10/22.13 ms/step, -1.4%, first token at 28k 11.35/11.97 against 11.08/11.31 s, replies identical on every start (A B A B, two rounds). The IQ8R case (group 256) is written but not exercised: a libr3d-bc row over a 256-block entry, libr4d row and block guards in the untested patches rad0109 and rad0110; the `.iqr` guard does not block it (IQ8R's weight form is plain rotated int8). The first sizing here (about 6 us a layer, skipped) was wrong: the whole fusion was missing on gfx11 and the measured gain is 0.35 ms a step.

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
