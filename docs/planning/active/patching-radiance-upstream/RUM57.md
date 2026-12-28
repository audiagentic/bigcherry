---
id: RUM57
order: 14
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T15:16:19.428526+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
work: M
---

# Make live expert moves pay: no slower than the static start, with a gain when hot experts shift

## Description

**Later.** Set aside on 25 December 2026: live moves stay in the code, off by default. Resume with the one card run named in the notes, when the owner wants live moves looked at again. Open, but nobody works on it now.

Since 28 December 2026 this item also holds, at the end of the notes: safety of a move, costs and policy, second copies of hot experts, and one allocator for all cards.

Owner 2026-12-22 (AEDT): switch live moves off, but this is still a feature to optimise. They are off by default (x-bigcherry.handoff.live_moves); code, records and calibration tools stay.

With a saved record and moves on, Flash-Next decode took about 39 ms per step against 20 ms without, and no move was committed (docs/evidence/RUM64/README.md). The helper does not take its native prequeue with a placement policy (r3_moe_worker.cpp, the `qualifies` test). How much of the cost is the lost prequeue and how much the policy's own work is not separated.

Also open: a Flash-Next helper stops on the shared fault flag during the fifth forced expert swap (four commit), older than the RUM54 effect-gate fix; root cause not established.

## Steps

Do in this order. Each step has a card-free harness first.

a. Separate the costs. Three starts of one build on flashnext-4gpu: A plain; B x-bigcherry.handoff.prequeue: off; C x-bigcherry.handoff.live_moves: on with the existing record. B-A is the prequeue, C-B is the policy. Harness: none to write (the keys exist); confirm each arm from the helper's `native prequeue` log line and the manifest's live_policy_state.

b. Make prequeue work with the policy on. A committed epoch already retargets each drained, idle claim (NATIVE_PREQUEUE.md, `Claim::retarget`), and worker_move_slots calls retarget_bank at the commit; the exclusion is the `qualifies` test. Still to confirm: that lanes are drained for a policy transaction and for an abort, and that the policy's service and effect signals are still produced on the prequeued lane path. Harness: extend r3_native_prequeue_contract_test with drain, commit, retarget, re-arm and with an abort that keeps the old generation; extend r3_forced_move_test so a refused retarget blocks COMMITTED; put the qualification in a function a test calls. Then a card reply check with at most four forced swaps (see d).

c. Find why 82 evaluations proposed no move. Each ended in no_improvement_or_margin, flat_heat or abort_cooldown, and the log keeps only counts: add a tally per reason (r3_policy_driver_test asserts it). unwatermarked_heat=1 is expected for file-fed heat (worker_policy_config.h accepts it and records it), so it is not by itself the fault. Harness: r3_policy_replay, which exists and needs no GPU, over heat snapshots recorded from one card run; compare tail heat share of the start placement with what the plan would reach at the record's margin and at smaller ones. Outcome is one of: placement already good, margin too high, or heat feed wrong.

d. Explain the helper stop after forced moves and the output drift. Harness: r3_forced_move_test with six alternating swaps against the fake operations; if it does not reproduce, the card repro is bc-serve quality flashnext-4gpu with --lab-experiment auto_swap a_layer 0 a_expert 1, repeat 24, pace_requests 16.

Merged from RUM54, after d: either reapply the lane-signal work (PR #3228, head 70eaaed2a, refs/pull/3228/head) and exercise a kept or reverted gate verdict and reply identity across a move, or remove the effect stage as designed in completed RUM54. A fresh calibration cannot reach planner-ready on main until one of the two lands.

## Detailed Solution & Technical Design

Learned placement between sessions (first of the two RUM57 routes; live moves come after).

Where: the serving session only (components/serving: learned_placement.{h,cpp}, session.cpp planning and teardown). No engine, kernel or protocol change. Key x-bigcherry.handoff.learned-placement: off (default) or on.

What is counted: the engine's existing route histogram, one count per (layer, expert) each time the router picks it, on every rank. Counts only: no tokens, prompts or request identity. On keeps the histogram that a plain start otherwise drops.

Decay: the store keeps at most as many routes as the largest single run folded into it. After adding a run, everything is scaled to that total. A run of the largest size seen replaces about half the history, a short run moves it little. The cap is measured, not chosen.

Storage: <work-root>/learned-placement/<digest of model file name and expert shape>.counts (magic, entry count, largest run, one double per expert), written by rename. Nothing about an engine, library or container build is in the key, so a bump or a reconversion keeps the history. The ranking made from it is the .hot-first file beside it.

How a plain start reads it: before the stored-plan lookup, set handoff.heat to the ranking file. The heat file is not part of the measurement key, so a changed ranking seals the stored plan again and measures nothing.

Failure and fallback: nothing here may stop a start. No store, a store or seed of another shape, no --work-root, no helpers, histogram off, or any read or write error: place by the config's heat file and say so. Lab, scoring and calibration runs neither learn nor apply. An owner that is killed leaves the histogram in its run directory; the next start in that directory folds it. A folded histogram is renamed, so it counts once. Deleting the store forgets.

Stays default: off. It goes on in a shipped config only after a card run shows the counting cost, with the standard gate load as its own arm.

### Remaining steps b, c, d and the effect stage (design, 2026-12-23)

**Headroom, measured without cards (step 0, done 2026-12-23; [evidence](../../../evidence/2026-12-23-live-moves-headroom/README.md)).** A gain is possible, so the item stays open. The owner has decided (2026-12-22) that live moves stay in the code, off by default, and are optimised here.
- Decode, one stream: the best map known in advance gains 0.05 ms of a 19.4 ms step on average and 0.18 ms at most.
- Reading prompts: with the shipped list, prose and other languages may lose up to about 110 ms of a 610 ms chunk to the tail helper. This rests on older times per route and needs a card run.
- A start from learned placement that has seen mixed traffic gets nearly all of both. Live moves add something only when a kind of traffic arrives that the server has not learned.

**Next, before b, c, d and the effect stage:** one card run on flashnext-4gpu, cold prompts of about 27K tokens of prose and of code, learned placement off and on, two starts each. The earlier card test used short prompts.
- Prose reads faster by more than the repeat spread, code no slower: propose learned placement for the shipped config, then go on with d and b for traffic the server has not learned.
- No difference: the estimate is wrong. Record it and ask the owner before more work on live moves.

**b. Prequeue with the policy on.** Read in the code:
- A commit is already safe. Every lane has drained and waits in `acknowledge_drain` while the epoch thread runs `Participant::commit`, which calls `activate_bank` and then `retarget_prequeue`. The latter syncs each lane, rebuilds `src` and `live` and moves the claim. The front kernel rewrites every table entry on each request, so no old address survives.
- An abort needs no work. `active_epoch` changes only at the commit, so the claim still names the serving generation when the lanes arm again.
- A refused retarget returns false from the epoch tick and stops the helper. That is the existing fail-closed path.
- The policy's inputs do not come from the prequeued lanes: heat is the engine's histogram, and the service signal uses large lanes, which are never prequeued.

So the change is the `qualifies` test alone, for the policy and for forced moves, after the tests below. `power_save` stays required.

**c. Why nothing was proposed.** Known: 11 of 13 evaluations ended at the effect gate, which has no data. The other 2 found no improvement at the margin. Step 0 answers whether that verdict is right; no separate work.

**d. Helper stop at the fifth forced swap.** The card-free harness named in Steps cannot find it: `full_budget_swaps` in r3_forced_move_test already completes 1000 alternating swaps with the production budgets. The fault is therefore in what that test fakes: the upload, the device tables or the lane threads. The helper now prints who asked for the stop (`worker_stop_cause.h`), which the failing runs predate or did not record. One card run gives the source line. Only then design a fix.

**Effect stage: remove it rather than feed it (RUM54's design), if step 0 passes.** The unmerged lane signal (PR #3228) needs `RADIANCE_AQL_PROFILE` on every stream while the policy is on, and it times only large lanes, so it judges prompt reading and never sees the decode steps that a move is meant to help. The replacement check is the step time the engine already reports, compared before and after a move.

## Code Samples & Guidance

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

```
# step 0: headroom (extends r3_policy_replay; no GPU)
for window in windows(recorded requests):
    for map in (static map, best map for this window within the budgets):
        step[map] = sum over layers of max over helpers h of
                        fixed_us[h] + routed_rows(layer, h, map) * us_per_row[h]
    gain[window] = step[static] - step[best]
report gain / measured_step for every window, beside the repeat spread
proof of no gain = the best map gains nothing in every window, within the error of the fitted costs
# the best map is an upper limit: it knows the window in advance and moves for free

# b: qualification, in a function the tests call
bool prequeue_qualifies(format, cfg):
    return (format is IQ8R or W4NL64) and cfg.prequeue_auto and cfg.power_save
    # policy and forced moves no longer exclude it: the commit retargets, an abort leaves the claim

# d: one card run
bc-serve quality flashnext-4gpu --lab-experiment auto_swap, a_layer 0, a_expert 1, repeat 6, pace_requests 16
read the helper's stop line: phase, transaction, placement_fault, journal_fault, cause
    cause names a source line      -> fix that path, add it to the fake operations, then 24 swaps
    cause is a signal              -> the engine stopped it: read the engine's fault first
    six swaps commit               -> repeat 24 once; if clean, record it as no longer reproducible

# after a move, without the effect stage
before = median step ms over N decode steps of width w      # engine histogram, same width
after  = median step ms over N decode steps of width w
if after > before + spread(before): propose the inverse move once and ban the pair for the revert time
```

## Files



## Validation

a: the three times recorded in evidence. b: harness tests pass; card replies with prequeue and moves identical to the original path within numerics. c: the reason tally and a replay result that names the cause. d: all 24 forced swaps commit with no helper stop, replies compared with the no-move run (KL alone cannot judge a move on this model). Then the default-on gate in Acceptance Criteria.

Learned placement, smallest disproving test (card-free): the real fold and rank code over a recording of mixed traffic, learned on one half of the prompts and scored on the other, against the fixed seed list. Done on one Flash-Next four-card recording: code 97.9 to 99.2-99.4, coding agent 98.9 to 99.4-99.6, prose 85.3 to 98.6-99.1, other languages 84.6 to 97.5-98.0 percent of routes on the engine and XTX cards; the standard load fell from 96.4 to 94.1-94.3. Round-trip test bc_learned_placement_test.

Card test: two starts of one build on flashnext-4gpu, learned on against off, with the store filled by a first session: ms per step at one and eight streams, prefill, on code and prose.

Stop rule: keep it off and out of every shipped config if counting costs a measurable part of a decode step (more than the spread between repeats of the same start), or if the learned placement is slower on code or agent traffic than the fixed list. Drop the feature if neither prose nor other languages gets faster.

Remaining steps, smallest disproving test first:
0. Done 2026-12-23, see the design. Headroom replay on a recorded flashnext-4gpu run (prose followed by code). Stop only if the best map gains nothing in every window, within the error of the fitted costs; a small gain is reported and the work goes on.
d. One forced-swap card run with the present build; the stop line names the cause.
b. r3_native_prequeue_contract_test: drain, commit, retarget, arm again; the same with an abort, after which the claim must match the old bank and epoch. r3_forced_move_test: `retarget_fails` must block the COMMITTED acknowledgement. Then a card start with the policy on and no move proposed: step time equal to the plain start within the spread, and the log line `native prequeue on`.
Stop rule: if the policy with prequeue on and no moves is slower than the plain start beyond the spread, leave the exclusion in place.

## Effort & Risk

M to L. The gain may not exist if the static placement already matches live traffic; step c tells early.

## Standards



## Acceptance Criteria

Live moves are switched on by default only when a start with them on is no slower than the plain start and shows a gain on a workload whose hot experts shift. No helper stops under repeated forced or policy moves on the four-card set. Serving never refuses on a record.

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
