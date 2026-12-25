---
id: RSC51
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T22:50:03.083505+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-4
priority: P3
work: S
---

# A fresh Flash-Next start measures five times where two are enough

## Description

A start without a usable stored plan runs the measuring engine once per round, about 55 s each. The production layout `flashnext-4gpu` now takes five rounds, not the four first reported. From one start on 25 December 2026 (release 2130.1.0, cache 524,288 tokens):

| Round | Host pool | Experts reserved on the R9700 | Outcome |
|---|---|---|---|
| 1 | 9,216 MiB | 0 | needs 12,034 MiB |
| 2 | 12,034 MiB | 0 | good; the R9700 has room for 6,467 experts, so they are reserved |
| 3 | 12,034 MiB | 6,467 | refused: the RX 6900 XT has no experts left |
| 4 | 9,216 MiB | 0 | the same as round 1 |
| 5 | 12,034 MiB | 0 | the same as round 2; this plan is served |

Rounds 3, 4 and 5 add nothing. Their log also ends in a WARNING about a fault that is not one. The same start on 24 December stopped round 3 in another way: helper 2 exited with `native prequeue: no live expert`.

The other four production layouts measure twice, once only to correct the host pool.

A start that reuses a stored plan is not affected. A new release alone does not cause a fresh measurement; a changed model, layout, card set or memory setting does.

## Steps

1. [ ] **Do not reserve experts when that leaves a helper with none.** Five rounds become two on flashnext-4gpu. S.
2. [ ] **Start with the pool the last measurement of this configuration needed.** Two rounds become one when an older entry exists. S.
3. [ ] One fresh start of flashnext-4gpu on cards, added to a start that is needed anyway.

Both in one PR, bc-serve only, no radiance patch. bigcherry-4 builds; steps 1 and 2 need no cards. Design review: codex-rum64-212. Code review: bigcherry-3.

## Detailed Solution & Technical Design

### Step 1: keep the plan that is already measured

When round 2 has converged, `derive_engine_first` gives the number N of experts the engine card can hold. bc-serve then measures again with N reserved. On this layout the helpers can hold 21,029 of 25,078 experts. With N = 6,467 only 18,611 are left. The two XTX cards take them all, and the tail helper gets none. A helper without experts cannot be measured or started.

The owner planner can tell this before anything starts. It needs only the model, the budgets and N, and takes no cards. So: plan the owners with N; if a helper has none, the measurement in hand is the final plan.

**No speed is lost.** The served plan is the one served today, because round 5 repeats round 2. In that plan the R9700 already holds every expert the helpers do not (4,049). Reserving more would only move cold experts away from helpers. When release 23.2 moved from this plan to the reserved one, one stream went from 136.1 to 131.0 tok/s (RUM36), so there is no reason to look for a smaller N.

The rule acts only where the start fails today. Layouts whose helpers all keep experts are planned as before.

### Step 2: a better first pool

The pool is `embedding + experts no helper holds / ranks + staging + margin`. Before round 1, bc-serve knows the second term (owner planner) and the margin (calibration). Embedding and staging come from the engine's plan. The stored entry of the same configuration has them, also when its key no longer matches.

- Entry present and readable: put its embedding and staging, the experts from the owner planner and today's margin into `derived_host_pool_mib`. Use the result as the pool of round 1.
- No entry, or it cannot be read: today's first pool.
- Engine-only layout with experts: today's first pool. There the pool is either 0 or everything, which only the measurement decides (NCK27).
- The predicted pool does not fit the free host memory: today's first pool.

The prediction is never trusted. Round 1 still derives the pool from its own measurement. If the two differ, it measures again, as today. A wrong prediction therefore costs nothing extra.

The entry must not decide anything else. Its plan, owner map and counts are not read.

### Not done: accept a slightly smaller reservation

The earlier idea was to skip the round that corrects 746 reserved experts to 737. That case came from a cache of 1.4 million tokens. With 524,288 tokens the production layout no longer reaches it. The totals of the two rounds also differed a little (one expert, 2.5 MB), so equality could not be shown without a tolerance.

## Code Samples & Guidance

```cpp
// rank_demand.{h,cpp}: one more reason
enum class EngineFirstReason { ..., helper_would_be_empty };   // name "helper_would_be_empty"

// session.cpp, where the first reservation is accepted (now: `if (first.reason == derived) { ... }`)
EngineFirstDerivation first = bound_engine_first(room, routed, helper_held);
if (first.reason == EngineFirstReason::derived && !handoff.empty()) {
    // the same draft request as this round, with N reserved: no cards, no process, no file kept
    NativeWriterRequest probe = draft_request;
    probe.engine_resident_units = first.units;
    const auto planned = write_native_manifest(probe).built.document;
    for (const auto& h : planned.at("/spec/plan/owner_map/helpers"_json_pointer))
        if (h.at("count") == 0) { first = {EngineFirstReason::helper_would_be_empty, 0}; break; }
}
// reason != derived: falls through and seals the measurement in hand (this path exists today for no_room)
// log: "plan: engine-first helper_would_be_empty: reserving 6467 experts leaves helper 2 none; this measure is the plan"
```

A throw inside the probe must not end the start. Catch it, log it, and go on as today.

```cpp
// session.cpp, before the first round, only when !carried
std::optional<int64_t> predicted_pool() {
    const auto old = stored_pool_terms(cache);          // embedding, staging of the entry at cache->index; any key
    if (!old) return {};
    const auto owners = draft_owner_map(units = 0);     // same probe as above
    if (owners.routed && owners.helpers.empty()) return {};   // engine only: 0 or all, only measured
    MeasuredResourceInputs r{};
    r.host_embedding_bytes = old->embedding;
    r.staging_bytes        = old->staging;
    r.unowned_expert_bytes = canonical_bytes_not_owned(model, owners);   // the loop in p1_producer.cpp, moved out
    r.host_pool_margin_calibration.mib = current_margin();
    if (!owners.helpers.empty()) r.helper_footprints = placeholder;      // as in the real call: not the all-resident case
    return derived_host_pool_mib(r, engine_ranks);
}

if (auto p = predicted_pool(); p && *p != initial_pool && fits_free_memory(*p)) {
    round_options.sets.push_back("memory.host_pool_mib=" + std::to_string(*p));   // as the carried path does
    measuring_pool = *p;
    measured_pools = {*p};        // initial_pool may still be tried once if the measurement asks for it
}
```

`initial_pool` stays the configured value everywhere else: the static key check, and the restart after a refused reservation. After such a restart the prediction is not used again.

Numbers to use in tests: embedding 1,271,398,400, experts 10,262,336,264, staging 10,920,448, margin 1,024 MiB, one rank gives 12,034 MiB. Two ranks of qwen4-tp2-xtx-iq8r: 1,017,118,720, 32,715,571,200, 17,630,208 give 17,611 MiB.

## Files

- `engines/radiance/components/serving/session.cpp`: the check before a reservation, the predicted first pool
- `engines/radiance/components/serving/rank_demand.{h,cpp}`: the new reason
- `engines/radiance/components/serving/stored_manifest_cache.{h,cpp}`: read the two terms of an entry
- `engines/radiance/components/serving/v2/p1_producer.cpp`: the byte count of experts without a helper becomes a shared function
- Tests: `session_test.cpp` (beside `engine_first_remeasure_is_derived_and_falls_back`), `manifest_writer_v3_test.cpp`

## Validation

Without cards, with the fake engine of `session_test.cpp`. Count the measuring starts:

| Case | Expected |
|---|---|
| N leaves one helper with no experts, wrong first pool, no entry | 2 rounds, no WARNING, no reservation in the manifest |
| the same, compared with main | the same owner map, pool and memory plan |
| N leaves every helper with experts | as main |
| the owner probe throws | as main |
| entry with another key, right terms | 1 round for an unreserved plan |
| entry with wrong terms | as many rounds as without it, never more |
| entry damaged, or no entry | as main |
| engine-only layout with experts | the first pool is as on main |
| predicted pool above free memory | the first pool is as on main |
| a stored plan that is reused | no probe and no prediction |

**On cards:** one fresh start of flashnext-4gpu. Two rounds at most, the same helper counts as today (9,723 / 9,723 / 1,583), and one finished request.

## Effort & Risk

Small. The served plan does not change, so there is no speed to measure.

- The probe could leave files or take a card. It uses the draft writer, which does neither; a test checks the run folder.
- A stale entry could steer more than the first pool. Only two numbers are read from it.

## Standards



## Acceptance Criteria

- [ ] A fresh start of flashnext-4gpu measures at most twice, and once when an older entry of the configuration exists.
- [ ] No `engine_first_fallback` warning on that start.
- [ ] The served plan is the same as before the change.
- [ ] No rule reads a model or layout name, and no new constant.

## Notes

No work at first (team lead, 2026-12-23). Later the same day the lead asked for the plan: predict the host pool from measured inputs before round 1, and accept a small engine_units refinement without another full round, derived from the held count with no literal tolerance. Each round takes about 55 s even when the files are already cached.

Recorded first as RSC50; renumbered because another open change takes that ID.

2026-12-25, bigcherry-3: designed from the logs of the starts on 23 to 25 December; no new runs. Two causes found: the reservation that leaves a helper empty (rounds 3 to 5) and the first pool (round 1). The second point of the lead's request, accepting a small correction of the reservation, is dropped; the reason is in the design.

## Change Log

- 2026-12-23T22:50:03.083505+00:00 (created-by): Created by bigcherry-4
- 2026-12-23T22:50:08.659232+00:00 (updated-by): Updated: section:description, section:notes
- 2026-12-25T11:16:05.998492+00:00 (updated-by): Updated: section:title, skill='intermediate', section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-25T11:16:06.086231+00:00 (updated-by): Updated: section:notes
