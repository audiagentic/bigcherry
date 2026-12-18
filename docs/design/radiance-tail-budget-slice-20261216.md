# Slice draft: a derived tail budget for helper layouts with a tail group

Status: draft for the consolidated Radiance plan (trunk, handoff and prefill programme). Not yet a plan item. Written
2026-12-16 from a measured curve and a read of the serving resolver; nothing in this document was run by its author.

## Why

On the shipped four-card Flash-Next layout (engine card, two head helpers, one slower tail helper) the tail card was the
slowest helper in 81% of prefill layer-chunks and 73% of decode layers. Shrinking what it owns moves its experts to the
engine's pinned host pool, which the host link carries easily (stager traffic measured at 0.2 to 0.4 GB/s against about
7 GB/s).

Measured curve (same release, a fresh plan per arm, cold 27K prompt twice, single-stream decode, eight streams):

| tail owns | experts / GiB | cold 27K TTFT | decode step (1 stream) | 8 streams |
|---|---|---|---|---|
| 100% (today) | 4,941 / 11.66 | 9.25, 9.11 s | 24.0 ms | 214-218 tok/s |
| 75% | 3,704 / 8.74 | 8.38, 8.61 s | 23.55 ms | 221 |
| 50% | 2,470 / 5.83 | 7.67, 7.64 s | 23.26 ms | 228 |
| 25% | 1,235 / 2.92 | 7.17, 7.10 s | 23.19 ms | 242 |
| 10% | 494 / 1.17 | 7.10, 7.04 s | 22.98 ms | 240 |
| no tail card (two-XTX layout) | - | 8.04, 7.93 s | - | - |

The knee is near 25%: TTFT -23%, decode step -3.4%, eight streams +11%. Below it the gain is flat. Tokens per step
differ between plans (2.70 to 3.41), so only ms/step is comparable for decode.

## The rule

The tail card's budget is the largest set of experts for which its predicted per-layer helper time does not exceed the
slowest head helper's, at the routes the plan measures. A helper's time per layer-chunk is a fixed cost plus a cost per
route (prefill fit: tail 1.70 ms + 1.91 µs per route; XTX 0.56 ms + 0.24 µs per route). Equalising at the window's
routes gives a ceiling near a quarter of today's tail routes, and the measured knee agrees.

- An explicit `budget-mib` on the tail group stays and overrides the rule (for experiments).
- With no `budget-mib` the budget is derived, as it already is from card size and worker footprint (serving.cpp, the
  budget-derived path; resources.cpp). The shipped yaml carries no literal.
- Inputs are calibration records (serving manifest v2, S8): per card architecture, the fixed cost and the per-route
  cost of a layer-chunk, with `source: seed|cache` and evidence. They are scoped to model, helper build, architecture and
  inventory and not to the owner map, which is the rule's output. A committed seed for the Flash-Next four-card layout
  cites this curve as its evidence. A missing record keeps today's full budget and says so in provenance.
- Expert route rates per expert come from the heat histogram, because the hot-first file is a ranking without counts.

## Parts

(a) **Card-free (done, see the derived-budget PR).** The resolver applies the share when it derives the budgets (no
`budget-mib` on the tail group; an explicit value is untouched and wins). Records, scoped by the existing match (model,
layout, objective) and keyed per card architecture where the cost belongs to a card:

- `calibration.helper.<arch>.service_fixed_us` and `.service_ns_per_route`: a card's fit (what the helper prints as
  `service large ...`), for the tail's architecture and each head architecture;
- `calibration.helper_tail.window_tail_routes` and `.window_head_routes`: the routes per layer-chunk the tail and the
  slowest head served at the tail's full budget when the fits were taken;
- with all of those present the share is the rule: head time = fixed + ns x routes; ceiling routes = (head time - tail
  fixed) / tail ns; share = ceiling / tail window routes, in parts per million, the larger head time of two head
  architectures setting the ceiling; a tail whose fixed cost alone exceeds the head's time is refused with that reason;
- otherwise `calibration.helper_tail.budget_fraction_ppm`, a measured share; the release carries one seed, 250,000 for
  layout `flashnext-4gpu`, citing the curve above. No other layout has a seed: `flashnext-4gpu-bf16i8`, the two
  `flashnext-2xtx-rdna2-tail` layouts and `flashnext-tp2xtx` keep the tail's full budget until their own records exist
  (evidence, never a precondition). `flashnext-tp2xtx` stays out until it has its own curve;
- neither: the full derived budget, as before. The provenance of `memory.helper_budgets_mib` names the records used.

Fits and window values are integers (calibration values are integers, strings or booleans). Nothing writes the fit
records yet: the helper prints them at exit, and a cache file carries them by hand or by a later tool.
Tests: the rule's arithmetic and refusals, record precedence, head-architecture ceiling, scope (a layout other than
the seeded one gets nothing), the release seed, a cache record over a seed.

(b) **Service-time totals in the helper (done, see the helper PR).** What already existed: every large-lane request
is sampled with device events and one small-lane request in 64; the exit report prints per-lane stage means; the
routed-rows-against-time pairs reached only the placement policy's source, and only when the policy is enabled, large
lanes only. What the change adds: totals kept for every sampled request whether or not the policy is on, in plain
per-lane accumulators (single writer, no allocation, no device work), merged after the lanes join: for the large lanes
the sums for a least-squares fit of service time = fixed + per-routed-row cost, and for each small lane class the mean
service time. They are printed at helper exit as `service large ...` and `service small class=...` lines.
Limits, stated plainly: the numbers leave the process only through the helper's log at exit (a live read by the engine
would need a change to the shared-memory protocol, which the 64-byte service slot cannot take); the routed-row pairs
exist where the stage timing is complete (not for a native-format helper program); small lanes carry no routed rows, so
no per-row fit there; a layer-class split is not kept because a helper's time depends on rows and routes, not on which
layer they came from.

(c) **One validation window** at the derived budget: ms/step at one and eight streams and cold 27K TTFT, plus the
other Flash-Next layouts that have a tail group (each from its own records). Decode with the draft depth fixed, since
acceptance moves with the plan.

Result (release 2090.26.0, same build, seeded 25% share against an explicit full budget): cold 27K TTFT 7.36/7.28 s
against 9.38/9.35 s (-22%); decode step 23.15 against 23.98 ms (-3.5%); eight streams 236 against 222 tok/s (+6%);
tokens per step 3.09 against 2.83. A temperature-0 text check matched for the first ~40 tokens and then differed by one
word.

**Quality gate: KL divergence, not text identity.** A placement change is numerically different by design. In the
engine's merge kernel (`mailbox_add_rows_kernel`) each helper returns one row per token: the router-weighted sum of the
token's experts it owns, in slot order with an f32 accumulator, narrowed once to bf16 (fp16 when the combiner is on). The
engine then adds its own local slots in slot order in f32, then each helper's row in helper order, and narrows to bf16.
So which expert sits on the engine, a head or the tail decides which partial sums exist and where the single narrowing
happens; moving experts changes the rounding, and a greedy decode can then diverge after some tokens. The gate for a
placement change:

- reference: the full-budget placement (an explicit `budget-mib`), scored on the standard KL document set with no
  speculation (as in the placement-orientation evidence: mean, median, p99, max, top-1 agreement, non-finite count);
- candidate: the derived share, same documents;
- noise floor: the same placement started twice. The source gives no reason these differ (no atomics or races in the
  merge, fixed loop orders), so the expectation is KL 0 and top-1 100%; the helper arms have not been repeated to show it,
  so the repeat is part of the gate, not assumed;
- pass criteria are not borrowed from another placement's spread. They are: a repeated same-placement noise floor; KL and top-1
  stratified (by position in the document and by whether the token's routes touch the moved experts); no non-finite values; the
  actual route distribution compared with the seed's prediction (the seed predicted about 1.2% of routes on the tail; about 10% was
  observed, so the tail share is judged on measured routes, not the prediction); prefill and decode ms; the eight-stream result for
  regression; staging overflow zero; pinned-memory admission; stored-plan reuse; and a revalidation of the seed after any release
  change that touches placement or the helper.
Text identity is not a gate for a placement change.

## Risks

- **Which layouts have a tail group.** In the shipped release only the Flash-Next layouts: `flashnext-4gpu`,
  `flashnext-4gpu-bf16i8`, `flashnext-2xtx-rdna2-tail` (and its combine variant) and `flashnext-tp2xtx`. No Qwen4 and
  no 27B layout has a tail group, so they take nothing from this rule (the earlier draft said they would; that was
  wrong). The one multi-rank case is `flashnext-tp2xtx`: two engine ranks, so resource admission multiplies the unowned
  expert bytes by two, and its `host-pool-mib: 2048` is an explicit setting, so a smaller tail there needs that
  setting raised or removed or the plan is refused. At the 25% point the tail gives up about 8.7 GiB, which would be
  about 17.5 GiB of pinned memory for two ranks (an estimate from the one-rank layout; its own plan decides).
- **Host memory.** The engine's pinned host pool absorbs every unowned expert. Measured pool on one engine card: 5.85 GiB
  today, 8.77 GiB at 75%, 14.59 GiB at 25%, 16.34 GiB at 10% (+10.5 GiB). Resource admission multiplies the unowned
  bytes by the engine rank count (resources.cpp), so a multi-rank engine layout pays that per rank (see above for the one layout
  this affects). The host had about 118 GiB available of 188 when read;
  other residents (the n-gram table 47.7 GiB, checkpoint slots 7.9 GiB, the production server) set the real headroom, and
  the resolver's own admission is the authority.
- **Slab shrinks as the pool grows** (1,049 slab slots at today's plan, 575 at 10%): engine VRAM goes to the loan, so
  decode with a wide routing spread should be watched at eight streams and above.
- **Acceptance moves** with the plan (2.70 to 3.41 tokens per step); judge by ms/step and re-check the draft depth.
- **A fresh install on an unseen build** has no cache record and gets the full tail budget until a measurement lands,
  unless a seed matches.
- **Release bumps** invalidate cache records (build digests); seeds need re-evidence per bump or an exemption rule.

## Not exercised by this document

Everything above comes from the measured curve and a source read. The rule, the keys and the seed are card-free code and tests; the derived budget has not been run on a card; no multi-rank layout has been tried with any tail budget.
