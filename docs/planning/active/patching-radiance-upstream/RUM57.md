---
id: RUM57
order: 26
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T15:16:19.428526+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P3
work: M
---

# Make live expert moves pay: no slower than the static start, with a gain when hot experts shift

## Description

**29 December 2026.** The [mixed ranking](../../../evidence/RUM57/README.md) passed the independent 128-prompt speed check and the KL quality check after an initial solo control failed. Neither check showed a clear loss. Live moves are parked on Flash-Next and remain off by default. RUM57 stays open. Revisit moves if real prompts under the new ranking put clearly more than 3% of routes on the 6900 XT. The four inherited work areas remain open.

The immediate goal is to preserve the static start's speed while the policy watches. Move only when a persistent change in traffic can repay the full cost before it ends. Compare against the best safe static placement, including a learned start where it helps. No production layout or default change is proposed.

## Steps

1. Keep live moves off on Flash-Next. The reviewed static ranking is available for tests. The owner decides any production change.
2. Reopen the live-move investigation on this layout only if real prompts send clearly more than 3% of routes to the 6900 XT with the mixed ranking. The measured prose share was 3.06% over 44 traced layers. Steps 3 and 4 apply only after this trigger.
3. Before enabling moves, reproduce and resolve the fifth-swap stop and output discrepancy. Prove the transaction and both prequeue lanes safe on the card-free harness first. Measure the cost of watching with zero moves.
4. Validate the cost predictor and admission rule in observation only. Then test one idle placement plan, sustained shifts in both orders and the mixed soak. Each stage can stop independently. Second copies and engine-to-helper allocation remain separate later decisions.

## Detailed Solution & Technical Design

### What costs time today

At `800145f5c`, `serving.h::live_moves_on` reads the resolved `handoff.live_moves` with default `off`. The layout spelling is `x-bigcherry.handoff.live-moves`. A request to enable it and an active placement policy are different states. Record the resolved policy state and the actual lane status on each helper.

| Flash-Next, 22 December, stock power | Easy ms/step | Realistic ms/step |
|---|---:|---:|
| Plain, native prequeue | 19.82 | 19.37 |
| Prequeue off, no policy | 38.81 | 37.44 |
| Policy active with stored record, no moves | 38.88 | 37.36 |

These are historical single starts (see Notes and [RUM64](../../../evidence/RUM64/README.md)). Losing prequeue cost 18.99 and 18.07 ms per step. The residual differences were +0.07 and −0.08 ms. This does not bound policy overhead under current traffic. In `r3_moe_worker.cpp`, both early table budgeting and later preparation use `prequeue_qualifies`, which excludes policy and forced moves. The active small lane normally queues work ahead. Without it each request waits for dispatch. The penalty starts before the first proposal. Current helpers can prepare multiple small lanes and switch which one queues ahead. The old times cannot predict the cost on that path.

Actual exchanges add staging and transfer contention, queue drain, bank activation, table retargeting and rearming. The inherited layer-zero stress run committed 1,002 moves but raised median step time 3.4% and p95 31.1% at about four moves/s. It did not establish the cost at the policy's rate. Moving frequently can erase even a real reduction in helper time. Moving work off a helper that finishes early can save nothing.

`worker_heat.h` ranks toward a placement that reduces the last helper’s share of heat. A route count alone cannot tell which branch delayed completion. RUM64's longer control evaluated 82 times without a commit. In the separate 22 December comparison the existing `no_change_reason` tally reported 11 evaluations blocked by missing effect calibration and two without improvement at the margin. `lane_service_signal` is read but has no producer on the native path. A stored record can derive settings, while fresh calibration also lacks required planner service measurements. Lowering the heat margin cannot fix either problem. The fifth forced swap stop and output divergence after swaps remain unexplained.

### First decide whether there is time to recover

The [headroom replay](../../../evidence/2026-12-23-live-moves-headroom/README.md) estimated only 0.05 ms average and 0.18 ms maximum saving per 19.4 ms solo decode step even with foresight and free moves. The stronger hypothesis is a tail helper delaying unfamiliar prose or multilingual prefill, up to about 110 ms per 610 ms chunk using older costs. A learned mixed start removed most of that estimated opportunity. These figures are upper bounds under the replay assumptions, not timing results.

In a separate held-out replay of the real fold and rank code, the fraction of routes on the engine and XTX cards rose from 85.3% to 98.6–99.1% on prose and 84.6% to 97.5–98.0% on other languages. Code rose from 97.9% to 99.2–99.4% and agent traffic from 98.9% to 99.4–99.6%. The standard load fell from 96.4% to 94.1–94.3%. The short-prompt card test measured 19.3–19.9 ms per step across four starts. Treat route share as a diagnostic only.

The case to win is a server trained on one workload that then sees a different one. The old model put mixed learning at 124 ms of helper time per prose chunk against 122 ms with live moves. Decode is a regression guard only.

The reviewed protocol specified four cold starts on installed 2130.9.0 with the two-lane production Flash-Next file, static and previously trained learned placement in both orders, about 27K tokens each of prose and code. Freeze the training snapshot, exclude test prompts from learning and defeat prefix reuse. Keep release, power, lanes, KV capacity, helper budgets and draft settings fixed. Report prompt time and decode separately. Record large-lane time and route counts per helper on those starts. Refit the old costs and replay again before deciding. If those observations are missing, leave the estimate unverified. Require prose improvement beyond repeat spread and no code regression. Repeat the eight-client agent and easy controls in the same campaign because learned placement previously read 1.7–2.4% lower. A confirmed regression blocks promotion. Even a win here supports learning between starts only. For live moves require a remaining bottleneck after an unseen shift within a session.

### Preserve the serving path

Use one eligibility decision for slot budgeting and lane preparation. Keep format, device, dedicated lane, replay, comparison and explicit disable checks. Admit a moving configuration only for a tested source, destination, format and lane combination with room for both generations, including prequeue tables on every open lane. Recheck at the receiver. Fall back to static placement with its normal prequeue if movement cannot qualify. Never silently run a slower policy path.

Keep one owner per expert and use the existing epoch protocol. Start an exchange only when no request is running or waiting. Coordinate with admission so new work stops the plan after at most the current transaction. Measure that wait, including p95 and maximum. Sustained load without an idle gap means no moves. Moving under load is separate future work. Stage inactive copies without changing the serving map. At closure stop publication, release queued waits and drain every lane, including side lanes and the large lane. Check the last reader of each old slot. Prepare and validate the inactive bank and every replacement claim before READY, including about 0.8 MB per lane where applicable. Reserve measured old plus new bytes first. Refuse the exchange if the device cannot prepare both sets. Leave only the prepared switch after the decision. Fence delayed and duplicate acknowledgements by transaction, generation and epoch. Before the commit decision an abort keeps the previous bank and re-arms its claims. After the decision only forward completion is legal. `worker_move_slots.h` activates before retargeting. A failed retarget must withhold COMMITTED and stop service if the chosen epoch cannot be completed. Retire old bytes only after every participant confirms the new epoch and no reader remains. A later inverse exchange is a new transaction.

### Choose by time saved

Today's histogram mixes prompt and decode. At the same histogram publish step count separately per layer and expert for rows up to the largest small lane and rows above it. Use actual lane limits from the plan. Row width alone is ambiguous, since eight decoding sequences with four drafts can also exceed 32 rows. Only confirmed prompt chunks in the large band train the objective. Exclude mixed and uncertain steps. Keep small-band counts for regression checks. Consume deltas on helper zero outside dispatch. Reject stale, reset or mismatched windows. File heat is a prior only. Use the marginal counts for 2,048-row chunks and validate on held-out phases.

Replace the unpopulated relative-service effect gate as one coordinated calibration, derivation, manifest and replay change. [RUM54](../../completed/patching-radiance-upstream/RUM54.md) identifies the service-rate dependency in savings and residency. Replace that dependency with measured critical-path savings per matched step and measured step rate. Remove obsolete required quantities together with their consumers. Keep the existing record store and provenance checks. Require matching model, hardware, links, kernels, lanes, power and placement settings. An old, missing or incomplete record cannot authorize a move or block serving. No zero-filled timings, always-on stream profiling or extra synchronization per request.

Estimate each layer as serial work plus the longest concurrent branch, including exposed link, queue and compute time. Recompute the maximum including displaced experts for an entire target map. In the reviewer's old-cost reconstruction, prose needs 255 exchanges for the full estimated gain and 68 for half. The best single exchange saves 1.6 ms and the median 0.35 ms on a roughly 610 ms chunk. Applying noise to each one would discard the opportunity.

Order feasible exchanges by marginal saving and evaluate prefixes. Charge prediction error and repeat noise once per plan. Include transfer, drain, switch, rearm, possible admission delay and recovery reserve. Use upper measured costs per exchange, lower remaining prompt chunks from matched past phases and conservative idle capacity. A short idle interval may fund only a prefix. At four exchanges/s the full prose plan would take about a minute. Do not assume that opportunity exists. Hold on ties or missing bounds. Require persistence, residence through payback and measured cooldown. Stop at any transaction boundary on changed epoch, new work or changed demand. Never expose a partial exchange.

Judge the completed plan or a predeclared checkpoint as a whole, including any safe prefix interrupted by a request. Freeze new plans pending feedback. For feedback, publish bounded per-epoch engine timing summaries outside dispatch. Existing cumulative totals alone cannot give a matched p95. Exclude mixed steps and transition windows from steady-state comparisons, but include their elapsed time in end-to-end accounting. Compare like traffic before and after, with an unchanged control in validation. Missing or incomparable feedback freezes further moves. On a sustained loss, consider one separately costed recovery plan and suppress immediate retries.

### Existing placement between starts

Learned placement between sessions (first of the two RUM57 routes; live moves come after).

Where: the serving session only (components/serving: learned_placement.{h,cpp}, session.cpp planning and teardown). No engine, kernel or protocol change. Key x-bigcherry.handoff.learned-placement: off (default) or on.

What is counted: the engine's existing route histogram, one count per (layer, expert) each time the router picks it, on every rank. Counts only: no tokens, prompts or request identity. On keeps the histogram that a plain start otherwise drops.

Decay: the store keeps at most as many routes as the largest single run folded into it. After adding a run, everything is scaled to that total. A run of the largest size seen replaces about half the history, a short run moves it little. The cap is measured, not chosen.

Storage: <work-root>/learned-placement/<digest of model file name and expert shape>.counts (magic, entry count, largest run, one double per expert), written by rename. Nothing about an engine, library or container build is in the key, so a bump or a reconversion keeps the history. The ranking made from it is the .hot-first file beside it.

How a plain start reads it: before the stored-plan lookup, set handoff.heat to the ranking file. The heat file is not part of the measurement key, so a changed ranking seals the stored plan again and measures nothing.

Failure and fallback: nothing here may stop a start. No store, a store or seed of another shape, no --work-root, no helpers, histogram off, or any read or write error: place by the config's heat file and say so. Lab, scoring and calibration runs neither learn nor apply. An owner that is killed leaves the histogram in its run directory; the next start in that directory folds it. A folded histogram is renamed, so it counts once. Deleting the store forgets.

Learned placement remains off by default. Include the standard gate load and the existing `bc_learned_placement_test` round trip when checking it.

### Card-free replay after RV9887

The [replay and limits](../../../evidence/RUM57/README.md) were independently reproduced. Using the first complete B window to plan and later windows to score, the code-trained start saves a modeled 77.83 ms per prose chunk after 208 exchanges. The first 12 save 10.32 ms. The mixed start at 124.48 ms gains essentially nothing from moves. Old fits and mixed counts cannot establish payback. At four exchanges per second the full code-to-prose plan takes 52 seconds, longer than the recorded prose phase even without any requests. Do not credit gains before an idle opportunity.

The approved screen used static, learned, learned, static with stock power and trace, route counting in both, no training start. Freeze the mixed A ranking. Use cold 27K prose and code plus eight-client agent and easy controls. Record actual ownership, capacities and large-lane costs. The predicted prose saving was about 114 ms per 610 ms chunk. Unless prose improves in both pairs by more than the difference between static starts, park moves and report to the owner without tuning. A win requires refitting and replay on actual maps. Repeat losses on code, agent or easy block learned placement.

### Screen and correction after RV9888

The mixed ranking cut prose prefill by 8.7% and 9.0% with counting on. The original fit froze `local_us` even though it includes helper wait. After seeing both results, we corrected the estimate on these helper-limited layers. Keep the static training remainder (local plus wait minus slowest helper) and vary the slowest helper with the candidate map. The predicted 53 ms prose difference per full chunk compares with 58 and 60 ms measured over the traced layers. The corrected replay leaves 50 ms gross from shipped placement and zero from mixed on this recording. No migration was measured. Neither the recording nor the controls test a new traffic distribution.

## Code Samples & Guidance

Proposed prompt-only policy. Times use a common unit. No decision uses future traffic.

```
publish(layer, expert, rows, phase):
    band = small if rows <= largest_small_lane else large
    add route count to histogram[band, layer, expert]
    tag the interval with phase and epoch, excluding ambiguous deltas from training

on_window(w):
    if disabled or not eligible: return STATIC
    if not calibrated(w.identity) or not comparable_prompt_history(w): return OBSERVE
    if plan_open or feedback_pending or cooling_down: return HOLD
    if not persistent_shift(w.history): return HOLD
    target = static_placer(w.past_large_prompt_counts, current_helper_capacities)
    swaps = ordered_legal_exchanges(current, target, fixed_engine_ownership)
    best = none
    for prefix in feasible_prefixes(swaps, conservative_idle_budget):
        candidate = apply_copy(current, prefix)
        time(map) = sum(serial[layer] + max(branch_time(layer, card, map, w)
                        for card in active_cards) for layer in layers)
        lower = time(current) - time(candidate) - paired_error(prefix) - repeat_noise(w)
        cost = sum(upper_transaction_time(s) for s in prefix) + recovery_reserve(prefix)
        remaining = conservative_remaining_prompt_chunks(w.history)
        if bounds_unknown or lower <= 0 or remaining * lower <= cost: continue
        retain highest net saving, with payback_chunks = ceil(cost / lower)
    if best is none: return HOLD with reason
    if observing: return log_prediction(best)
    for swap in best:
        if not idle_admission_grant() or stale_plan(): break
        recheck ownership, epoch, receiver eligibility and room for both generations
        stage one incoming expert per receiver and verify every plane
        close publication, release queued waits and collect matching drains
        prepare inactive bank and all claims, verify before READY
        on any predecision failure: abort, restore old claims or stop, end plan
        publish commit decision once and switch prepared banks and claims
        if any participant cannot confirm: keep closed and fail safely
        rearm, reopen, retire after last reader, advance expected epoch
        release admission and stop if a request arrived
    if any committed: evaluate actual prefix after matched prompt windows
```

Existing learned-placement pseudocode follows.

```
# session, before the stored-plan lookup
if learned_placement == on and serve/start:
    store = work_root/learned-placement/sha(model_identity).counts
    fold(store, run_dir/heat.live)              # leftover of a killed owner
    ranked = rank_file(store, config_heat_file, config_heat_form)
    if ranked: set handoff.heat = ranked, heat_form = hot-first; resolve again
# session, after every child is verified gone
    fold(store, run_dir/heat.live)

fold(store, prefix):
    run = per expert max over prefix.rank*     # ranks hold the same experts or disjoint ones
    if no files or shapes differ: return 0
    old = read(store) or zeros
    largest = max(old.largest_run, sum(run))
    counts = old.counts + run
    if sum(counts) > largest: counts *= largest / sum(counts)
    write by rename(store, largest, counts)
    rename prefix.rank* to *.learned

rank_file(store, seed, form):
    if store missing or shape != seed: return none
    position = rank of each expert in the seed's order
    top = max(counts)
    key[e] = top - count[e]        if count[e] > 0     # seen: by use
             top + position[e]     otherwise           # never seen: seed order
    write by rename(store.hot-first, key)
```

## Files

Proposed scope under `engines/radiance/components/` for later work.

- `moe-remote/r3_moe_worker.cpp`, `worker_footprint.h`, `worker_slot_pool.h`, `worker_lanes.h`, `worker_move_slots.h` and `worker_epoch.h` for eligibility, reservations and epoch handling.
- `moe-remote/worker_heat.h`, `worker_policy_{driver,calibration,derive,effect,replay}.h` and corresponding tests for prediction, admission and feedback.
- `serving/serving.h`, `serving/session.cpp`, the policy record and manifest contracts, and engine timing publication for qualified observation windows. No production layout edits.

## Validation

All steps below are proposed after review. The 22 December separation and 23 December replay above are historical evidence.

1. Replay static, learned, causal and free-oracle maps on identical held-out windows. Include flat traffic, a short spike, persistent shift, reversal, an idle helper gaining heat, stale records and missing observations. Test idle starvation, arrival during an exchange, interrupted prefixes, whole-plan feedback and equality at break-even, no future information, bounded retries and no proposal without qualified costs. Require median prediction error at most 10%, p95 at most 20% and correct last helper in at least 80% of clear cases.
2. Exercise `r3_native_prequeue_contract_test`, `r3_forced_move_test`, policy driver and replay tests. Interleave lane switching with drain, abort and commit. Inject missing planes, exhausted slots, stale or repeated acknowledgements, busy readers, helper death on either side of commit and retarget failure. Check the bank, claim, bytes, ownership and first request after rearming. The existing 1,000 fake swaps cannot establish device correctness.
3. Run the long-prompt screen above first. If warranted, isolate the forced stop using the existing 24 repetitions of the layer-zero auto swap at pace 16. Record the first stop cause, commit epochs against engine steps and last completed lane requests. Compare fixed inputs and replayed routes with no swap, a static alternate placement and swap-back after a verified barrier. Check planes, logits and replies against repeat controls. KL alone cannot separate placement rounding from a wrong expert. Stop on unexplained divergence.
4. Compare static prequeue on, static off, policy with no proposals and policy with proposals on the same build in reversed pairs. Verify power, capacity, actual lanes and policy state. Include code, agent, prose and mixed traffic, 1, 4 and 8 clients, both shift directions and unchanged controls. Report prefill, decode, queue delay, median and tail step times, throughput, bytes moved, reasons to hold and time to recover cost. Charge every pause. Separate stress from the measured policy rate.
5. Retain the inherited safety and performance gates below, including 1,000 forced moves across eligible pairs near capacity with a 42K prompt, a two-hour mixed soak and calibrated startup overhead under 0.5 s on known cards.

The [screen and controls](../../../evidence/RUM57/README.md) include both the failed three-prompt control and the additional test fixed after it. Across 128 prompts the paired mean throughput difference was +0.50% (95% interval −0.66% to +1.68%) and median decode time per step rose 0.067%. KL rose 0.00141 (95% interval −0.00484 to +0.01023) against a common no-helper reference. The mixed ranking is isolated in `flashnext-4gpu-ranked`. The histogram lock and replay fixes passed the native blocking-writer test and stored replay tests in #4035. No card evidence attributes the earlier stalls conclusively to the lock.

## Effort & Risk

M to L. The main risk is that learned placement already captures the available gain. Stop before migration work if held-out traffic cannot pay for it.

## Standards



## Acceptance Criteria

Default stays off. No move without safe ownership, calibrated costs and evidence of a persistent gain. Idle exchanges only. Report new-request delay and stop for review on any admission regression beyond repeat spread. A missing record leaves serving available. Require no unexplained reply change or helper stop, no loss beyond repeat spread on unchanged traffic or while watching without moves, and a net gain beyond spread after shifts in both orders against the strongest static control. At the real move rate cap median step regression at 2% and p95 at 5% and report stress results separately. No oscillation during the soak. Failure keeps moves off. Passing permits an owner decision only.

## Notes

2026-12-20/21 measurements (four-card Flash-Next, rad-kld-corpus-4, 8240 positions, reference recorded on the same layout with no moves; control KL mean 1.25e-7, top1 100%). Four forced XTX-to-XTX swaps committed, none aborted: KL mean 0.0455, p99 0.534, max 3.59, top1 91.7%. XTX-to-6900XT swaps: mean 0.0433, p99 0.54, top1 91.7%. Same figures on the build before the RUM54 effect-gate fix. Schedule: --lab-experiment auto_swap a_layer 0 a_expert 1, repeat 4, pace_requests 16; with repeat 24 helper0 stops at the fifth transaction.

The KL figures do not show that moved experts are computed wrongly. A run with no moves and a different static placement (XTX helper budget 22000 MiB, which also shifts experts to the engine) scores mean 0.066, top1 88.5%: on this model a change in arithmetic redraws expert choices (VTP44), so plain KL cannot judge a move.

Checked after swapping two expert pairs and swapping them back: a re-uploaded expert's encoded planes equal the ones built at startup and arrive on the card intact; the placement digest equals the starting one; the engine's resident experts equal the control's. The lab schedule with no swap committed matches the control exactly, and telling Radiance that the host wrote device memory changes nothing. Still unexplained: documents processed after the swap back differ from the control (mean 0.04 to 0.065) though placement and bytes are restored. Not established whether all commits had landed before those documents (the four documents are 8240 positions in about five engine steps), so next: time the commits against the steps, or compare with the expert route replayed.

2026-12-22 (AEDT): RUM54 merged into this item. Its design (completed/patching-radiance-upstream/RUM54.md) records that a fresh calibration cannot reach planner-ready on main until one of the two options lands.

2026-12-22 (AEDT), step a (flashnext-4gpu, one start per arm, stock power, ms per step easy / realistic): A plain 19.82 / 19.37; B prequeue off 38.81 / 37.44; C policy on with the record 38.88 / 37.36. The whole cost is the lost native prequeue. C evaluated 13 times and proposed nothing: effect_not_calibrated 11, no_improvement_or_margin 2, heat_baseline 1.

Step c: the per-reason tally already exists (no_change_reason in the helper log). The effect gate gets no data: LaneServiceSource is constructed in r3_moe_worker.cpp and only read, nothing calls record(), so the effect stage cannot become ready (see completed RUM54).

Further options, not scheduled:
1. Learned placement between sessions: keep decayed per-expert route counts from real traffic (counts only, no prompt content) and rank the next start from them, with the shipped seed list as the start value. No live moves, so prequeue stays on. Missing: a plain start drops the histogram today, and the cost of counting per step is not measured.
2. Live moves use the same counts, once a move no longer costs prequeue and the effect stage gets data.
3. Per-layer balance between the XTX cards as a second term of the score. In one mixed-traffic sample the slower card was 6 to 7 percent over ideal, summed over layers, so that is the most it can recover.
4. An optional short calibration prompt set, run on request, that records which experts fire for a kind of work, for a new model or when there is no history.

2026-12-23 (AEDT), learned placement: the store is keyed by the model file name and its expert shape (layers and experts), with nothing about an engine, library or container build, so a bump or a reconversion keeps the history. The card test has the standard gate load as its own arm: learned placement stays out of shipped configs unless the step time on that load is within the spread between repeats.

2026-12-23 (AEDT), helper ranking with engine-local layers left out (branch node/ranking-fix, PR #3462): measured, not merged.

The fault: a layer with a protected expert is the engine's as a whole, but its other experts are still ranked for the helpers, which drop them: 1,630 picks and 3.85 GiB of helper VRAM stay empty on Flash-Next.

With the fix (flashnext-4gpu, against current main, prompts twice; tok/s main -> fix): each XTX helper fills (9,723 experts against about 9,000); host pool 12.92 -> 10.74 GiB; KV capacity 1,429,204 -> 1,536,948 tokens (+7.5 percent); decode ms per step unchanged; prose 8 streams +3.5 percent, prose 1 and 4 flat; coding agent at 1, 4 and 8 streams -1.3, -1.7 and -1.5 percent, the ranges at 1 and 4 not overlapping. That loss is a regression by the owner's rule, so the fix is not merged.

Engine reservation, tried as the way back: the fixed plan is engine-first no_room, so the engine reserves none of the hottest experts (737 today). A scratch build that asked to reserve 737 did not hold them: the reserved measurement held 0 and the start fell back to the single-pass plan (room_shrank). A reservation request alone does not move KV VRAM to experts, so whether the lost reservation causes the agent loss is untested. No further card time on it (lead's decision).

2026-12-23 (AEDT), learned placement card test (flashnext-4gpu, quiet host, off / on / on / off; tok/s off, off vs on, on):
- ms per step 19.3 to 19.9 in all four: counting and the learned ranking cost and gain nothing measurable
- standard load, 8 streams: real 263.7, 257.6 vs 272.1, 259.2; easy 345.2, 349.0 vs 337.7, 342.9
- coding agent 1 and 8: 121.2, 121.2 / 209.4, 211.0 vs 124.0, 121.6 / 207.8, 201.7
- code 1 and 8: 115.0, 122.0 / 264.1, 255.3 vs 125.2, 122.8 / 260.0, 253.9
- prose 1 and 8: 106.7, 106.9 / 238.3, 238.3 vs 114.5, 108.4 / 250.6, 239.0
- other 1 and 8: 127.2, 126.7 / 261.2, 251.0 vs 129.6, 131.8 / 268.5, 266.1
Same stored measurement, VRAM and helper ownership in all four; a session's counts are kept and used at the next start. Agent and easy at 8 streams read 1.7 to 2.4 percent lower with it on, other points level or higher; differences in tok/s follow tokens per step. The replay's gain in routes served from the fast cards does not show as step time on these loads, so it stays off and out of shipped configs.

OPEN ITEM, 2026-12-23 (AEDT): a changed heat file makes the next start measure again. Design below, waiting for the lead's ok; no code.

Cause. The planner spends some helper picks on experts of layers the engine keeps wholly local, and the helper drops them (1,630 picks on Flash-Next). How many picks land there depends on the ranking, so the bytes the helpers really hold depend on the heat file, so the engine's expert floor does, and the stored measurement is refused when it moves (seen with a learned ranking before #3464 kept those layers' places: floor 2,064,080,896 live against 1,871,388,672 planned). The stored plan's key does not include the heat file, on purpose.

Design: make the helpers' held bytes a function of the container and the budgets alone. Local picks are never made, and the budget is scaled by the share of ranked experts that are not in local layers, so about as many experts are held as today and no constant is chosen.

```
select_owned(container, policy, budgets, helper):
    local  = layers with 0 < declared experts < container.experts
    ranked = experts with a gate weight
    share  = count(ranked not in local) / count(ranked)        # container facts only
    order  = heat order, engine-first reservation removed (as today), local layers removed
    fill to budgets[helper] * share                            # was budgets[helper]
```

Flash-Next: share 92.55 percent; today's helpers hold 92.25 percent of their picks, so under the shipped heat file they would hold the same non-local experts in the same order plus about 64 (150 MiB), and the engine that many fewer. Not identical: the first start after the change refuses the stored floor once; after that no heat change moves it. #3462 filled the whole budget (about 1,700 more experts, engine reservation lost), which is what this does not do.

Open: with expert sizes that differ between layers the held bytes can differ by a few units between rankings; the floor is compared exactly, so the test below must show equal bytes, and if it cannot, the fill has to count experts, not bytes.

Smallest disproving test, in order: (1) unit test, a container with a protected layer: the shipped heat order, its reverse and a shuffle give equal held bytes per helper; (2) card, one build against current main with the shipped heat: coding agent and prose at 1, 4 and 8 streams, twice each, and a second start with a shuffled heat file that must not measure again.

Stop rule: agent at 1 or 4 streams below main's repeat range, or a second start that measures again: drop it.

2026-12-23 (AEDT), heat-file open item: two ways tried, neither merged, waiting for the lead's choice.
- Ranking-independent helper fill (drop engine-kept picks, scale budgets by the non-local share): not coded. The share of engine-kept picks in a hot prefix is 7.3 to 8.75 percent depending on budget, so the fill holds more than today at some budgets and fewer at others, and fewer refuses the stored plan once.
- Comparing the expert floor on the live split only (branch node/floor-physical-admission, local, 17 of 17 serving tests): disproved on the card. With the engine-kept layers ranked first, the start was refused on the next compared value, expert_ceiling (13,564,518,400 live against 14,398,672,896 planned), and measured again: engine VRAM 8.03 against 7.07 GiB, KV 1,367,164 against 1,429,204 tokens. The planned statics, experts, staging and KV fill the claimable VRAM exactly, so a ranking that raises the engine's share does not fit beside the stored KV pool whatever is compared.
Left: replay refits the KV pool to the live floor (no re-measure, KV capacity moves with the floor), the ranking-independent fill with one refusal, or leave it.

2026-12-23 (AEDT), heat-file open item, design for the lead's choice (replay refits KV to the live expert floor; no re-measurement).

What exists: the engine already refits its pools at every start (rad0011, refit_serving_pools): experts keep the live floor and the KV pool takes what is left, so a risen floor shrinks KV by exactly that without new code. What refuses the start is the replay check comparing numbers that are arithmetic from the helper owner map, not measurements: expert_floor, expert_ceiling and each card's engine_expert_plane.

```
check_engine_plan(planned, live):
    exact compare as today, without expert_floor, expert_ceiling, cards[].engine_expert_plane
    live.experts >= live.expert_floor                                   # was the planned floor
    statics + live.experts + live.stage + live.kv_resolved <= claimable  # as today
    if planned.kv_resolved >= planned.one_session and live.kv_resolved < live.one_session:
        refuse (gpu room)                                               # a session that fitted no longer does
plan check, on admission:
    if live floor != planned floor or live kv_resolved != planned kv_resolved:
        log "expert floor P -> L bytes, KV pool P -> L bytes"
```

Same-heat starts: the refit is untouched and every compared number is equal, so the engine's split is today's. The KV minimum: there is no configured one; the line above keeps the one the plan itself met (one full-length session).

Tests: card-free, a risen floor admitted with a smaller KV pool; refused when the experts are under the floor, when the total does not fit, and when KV falls below one session that the plan held. Card: one start with the reordered heat file on a stored plan: no measurement, KV tokens not below the 1,367,164 that today's re-measurement gives, then a same-heat start with KV 1,429,204 as today.

Stop rule: the reordered start measures again, or its KV is below today's re-measured figure.

2026-12-23 (AEDT), KV refit on the card (flashnext-4gpu, stored plan, one start each; expert floor bytes, KV tokens):
- shipped heat, twice: 1,871,388,672, 1,429,204, identical
- engine-kept layers ranked first: 1,037,234,176, 1,478,072, no measurement
- a learned ranking that raised the floor: 2,064,080,896, 1,417,800 (KV pool down 162.5 MB for a floor up 192.7 MB), no measurement, admitted
Correction to the floor-on-the-live-split result above: with the engine-kept layers ranked first the floor falls, it does not rise. The smaller KV seen there came from the re-measured plan, not from a risen floor, and the statement that a risen share cannot fit beside the stored pool holds only without the refit.

2026-12-25, parked. The owner decided that live moves stay in the code, off by default. One remaining step: one card run on flashnext-4gpu with cold prompts of about 27K tokens, prose and code, learned placement off and on, two starts each; bigcherry-4. No gain there closes this item.

**Brought over on 27 December from the closed ranking fix (#3462).**

2026-12-23 (AEDT), engine reservation under the ranking fix (PR #3462, held): design proposed, waiting for the lead's ok.

Findings. The engine-first reservation is what the converged measurement shows as not fitting the host pool: both the old and the fixed plan start at 9216 MiB, raise the pool to 12034 MiB and derive from that receipt. Old ranking: the engine's experts still do not fit, 746 units are reserved (737 after a second round). Fixed ranking: the helpers take 1,630 more, everything left fits, no_room, nothing reserved; the helpers get the hottest experts the engine used to hold. Coding agent at 8 streams then falls 4 percent (204 and 202 against 211 and 211 tok/s), prose rises 5 percent. That the lost reservation causes the fall is a hypothesis: the engine card computes its own experts beside the helpers, and holding none of the hottest leaves it less to do.

Step 0, smallest disproving test, before any rule is built: a scratch build of the fix that reserves 737 units, one start against the held PR's build, coding agent and prose at 1, 4 and 8 streams, twice each. If the agent figure does not come back to 211, the reservation is not the cause: stop, and look for it in the per-step helper and engine times.

Proposed rule (no constant): where the pool had to be raised above the configured host-pool size, the engine holds, hottest first, the experts that the raise was for.

```
after the converged measurement, if not carried and helpers exist:
    room = derive_engine_first(receipt)
    if room.units == 0 and measured_pool > configured_pool:
        unit = largest expert unit over the ranks
        room.units = ceil((measured_pool - configured_pool) / unit)
        room.reason = derived
    first = bound_engine_first(room, routed, helper_held)
    if first.reason == derived: reserve first.units and measure again (existing round)
    a second measurement that cannot hold them: the existing refine, then single-pass fallback
```

Cost to show: the reserved experts come out of the KV cache VRAM, about 2.8 GiB on Flash-Next if the whole raise is reserved, against about 1.7 GiB today. Open until step 0: whether the second measurement's pool need falls by the reserved bytes.

Pass rule: coding agent and prose at 1, 4 and 8 streams, none below the current main build; KV token capacity reported beside it. Stop rule: if no rule meets it, close #3462 and record the fix as not worth keeping.

2026-12-23 (AEDT), step 0 of the engine reservation (one start per arm, prompts twice; tok/s as main / fix / fix asked to reserve 737):
- coding agent 1 stream: 116.1, 116.6 / 114.3, 115.3 / 114.6, 115.0
- coding agent 4 streams: 161.0, 160.3 / 159.2, 156.7 / 160.2, 150.4
- coding agent 8 streams: 206.1, 211.7 / 202.9, 208.7 / 202.5, 209.7
- prose 1: 118.0, 124.2 / 123.8, 123.4 / 124.5, 123.1
- prose 4: 180.0, 179.2 / 178.0, 182.6 / 179.7, 182.5
- prose 8: 268.1, 267.8 / 277.5, 277.5 / 277.6, 276.3
- KV capacity: 1,429,204 tokens (20.69 GiB) / 1,536,948 (22.12 GiB) / same as fix
The reservation did not take: the reserved measurement held 0 of the 737 and the start fell back to the single-pass plan (room_shrank), so the third arm is a second copy of the fix and the hypothesis is untested. The rule proposed above cannot work as written: a reservation request alone does not move KV VRAM to experts. Agent loss on these prompts is about 1.5 percent (smaller than the 4 percent of the first check), prose 8 gains 3.5 percent, KV capacity rises 7.5 percent. Waiting for the lead's decision.

## Taken over on 28 December 2026: everything that waits for live moves to pay

Owner: consolidate the plans. These four items waited for this one. They start only after the card run named above shows that moves pay, in this order. The linked pages keep the full contracts, and their gates still apply.

### 1. Safety of a move ([RHP11](../../completed/patching-radiance-heat-placement/RHP11.md); includes RHP06, RHP20 mechanics and RHP03)
- **Left:** which layouts, card types and formats may move, with the reason where not, and the receiver checks it again. The fault cases that have no test yet: no spare slot (the whole exchange is refused), a missing plane, a late answer from a rank, a reader that is still busy after the commit, a lost or repeated answer, a helper that dies before or after the commit. At least 1,000 forced moves over all allowed pairs, near full memory and with a 42K prompt. One coherent status with a small checked snapshot; the snapshot never counts as proof of what is on a card.
- **Known:** helper-to-helper moves are built and off. 1,002 of 1,002 forced moves committed on 29 November, all in layer 0. The step-time gate **failed** while moving: 95th percentile +31.1 % against a limit of 5 %, median +3.4 % against 2 %, at about four moves a second. Not known: the same at the real rate of the policy, and whether replies change. `worker_epoch.h` refuses moves between engine and helper; that stays until part 4.
- **Resume:** a measured case for moves. The gate is then met, or measured at the policy's real rate.

### 2. Costs and policy ([RHP09](../../completed/patching-radiance-heat-placement/RHP09.md); includes RHP16, RHP07 and RCS10)
- **Left:** one measured cost model for cards, links and kernels in the existing calibration store. It predicts a layer's time as the serial part plus the slowest card, and must come within 10 % (median) and 20 % (95th percentile) on steps it has not seen, and name the last helper in at least 80 % of clear cases. Moves only when the cautious gain is above the cost of the move and the noise. No hand-picked number: a value is measured, or a stated override. It only observes until calibrated. A known set of cards starts in under 0.5 s. Then a workload shift in both orders and a two-hour mixed soak without moving experts back and forth.
- **Also:** lane sizes derived from the model, device and settings; a change of lanes only at idle and only after a bit-exact check.
- **Known:** today's objective in `worker_heat.h` is a share of heat, not time. Adding up times of single experts is wrong where work overlaps. Calibration records stay as shipped.
- **Resume:** a layout where placement by heat is measured to matter.

### 3. Second copies of hot experts ([RAD22](../../completed/patching-radiance-rdna3/RAD22.md))
- **Left:** a simulation first: 8 to 128 copied experts on both XTX, routed to the less loaded card, with the cost of the experts they push out; median, 95th and 99th percentile. Choose by how much an expert's load varies, not by its mean. It needs an exception from the rule that one card owns an expert, and is judged by KL, not by equal bits. It must not assume two helpers.
- **Known:** at most about 10 % of helper time, 2 to 3 % of the whole.
- **Resume:** moves pay, and the imbalance between helpers is measured.

### 4. One allocator for engine, host and helpers ([RHP13](../../completed/patching-radiance-heat-placement/RHP13.md); includes the host tier of RHP07)
- **Left:** experts move between engine and helper. The owner's direction of 1 November stands: one placement by heat in every case. Order: inventory without moves; reservations that count old plus new memory, cache and work-memory loans; loading a chosen expert for all ranks or for one helper, byte-exact; ready, abort and retire on the engine side; forced moves both ways with faults at each stage; then the policy from part 2; shared background copies and a host or CPU tier only on a measured need. Each stage is its own PR.
- **Known:** the engine's own mover handles host to card, helpers have theirs; a second table of addresses is not allowed. An exchange without room for old and new is refused. A step that has committed goes forward, never back.
- **Resume:** measured need for memory or time, after parts 1 and 2, with the owner's approval.

## Change Log

- 2026-12-19T15:16:19.428526+00:00 (created-by): Created by agent
- 2026-12-19T15:16:29.417354+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T15:36:56.826886+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-21T23:31:11.131702+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T09:11:33.882741+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-22T10:18:04.070860+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:11:17.383907+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples
- 2026-12-22T14:11:19.497578+00:00 (updated-by): Updated: section:validation
- 2026-12-22T14:11:49.110602+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:11:56.888889+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-22T16:20:53.266238+00:00 (updated-by): Updated: section:notes
- 2026-12-22T17:59:07.021293+00:00 (updated-by): Updated: section:notes
- 2026-12-22T18:08:43.967531+00:00 (updated-by): Updated: section:notes
- 2026-12-22T18:53:18.318953+00:00 (updated-by): Updated: section:notes
- 2026-12-22T18:54:24.515431+00:00 (updated-by): Updated: section:notes
- 2026-12-22T19:43:35.748161+00:00 (updated-by): Updated: section:notes
- 2026-12-23T03:50:22.437364+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-25T10:19:12.136479+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.321449+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.339917+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.016026+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:53:48.452107+00:00 (updated-by): Updated: order=14, priority='P2'
- 2026-12-28T22:00:55.948685+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-28T22:01:29.003788+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples

## Reviews

- RV9887
- 2026-12-28T22:03:30.768881+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-28T22:07:58.680491+00:00 (updated-by): Updated: section:detailed_solution
- RV9888
- 2026-12-28T22:45:09.757674+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution
- 2026-12-28T23:12:45.386641+00:00 (updated-by): Updated: section:description, section:steps, section:validation
- 2026-12-28T23:40:36.781169+00:00 (updated-by): Updated: priority='P3'
- 2026-12-29T10:24:22.173870+00:00 (updated-by): Updated: order=16
