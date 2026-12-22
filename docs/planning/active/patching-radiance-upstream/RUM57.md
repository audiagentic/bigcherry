---
id: RUM57
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-19T15:16:19.428526+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Make live expert moves pay: no slower than the static start, with a gain when hot experts shift

## Description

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



## Code Samples & Guidance



## Files



## Validation

a: the three times recorded in evidence. b: harness tests pass; card replies with prequeue and moves identical to the original path within numerics. c: the reason tally and a replay result that names the cause. d: all 24 forced swaps commit with no helper stop, replies compared with the no-move run (KL alone cannot judge a move on this model). Then the default-on gate in Acceptance Criteria.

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

## Change Log

- 2026-12-19T15:16:19.428526+00:00 (created-by): Created by agent
- 2026-12-19T15:16:29.417354+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T15:36:56.826886+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-21T23:31:11.131702+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-22T09:11:33.882741+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-22T10:18:04.070860+00:00 (updated-by): Updated: section:notes
- 2026-12-22T15:37:31.512562+00:00 (updated-by): Updated: section:notes
- 2026-12-22T16:20:29.303421+00:00 (updated-by): Updated: section:notes
