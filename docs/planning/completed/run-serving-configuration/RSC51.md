---
id: RSC51
order: 0
plan: run-serving-configuration
state: completed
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

1. [x] **Do not reserve experts when that leaves a helper with none.** Five rounds become two on flashnext-4gpu. S.
2. [x] **Start with the pool the last measurement of this configuration needed.** Two rounds become one once a measurement has written the configuration's record. S.
3. [x] One fresh start of flashnext-4gpu on cards, added to a start that is needed anyway.

Both in one PR, bc-serve only, no radiance patch. bigcherry-4 builds; steps 1 and 2 need no cards. Design review: codex-rum64-212. Code review: bigcherry-3.

## Detailed Solution & Technical Design

### Step 1: keep the plan that is already measured

When round 2 has converged, `derive_engine_first` gives the number N of experts the engine card can hold. bc-serve then measures again with N reserved. On this layout the helpers can hold 21,029 of 25,078 experts. With N = 6,467 only 18,611 are left. The two XTX cards take them all, and the tail helper gets none. A helper without experts cannot be measured or started.

The owner planner can tell this before anything starts. It needs only the model, the budgets and N, and takes no cards. So: plan the owners with N; if the planner refuses the placement, the measurement in hand is the final plan. A helper left with no expert is such a refusal (`owned-expert selection refused`); the planner never returns a helper with a count of 0. Only the reservation differs from the draft that round already planned, so the second measure's draft would be refused the same way.

**No speed is lost.** The served plan is the one served today, because round 5 repeats round 2. In that plan the R9700 already holds every expert the helpers do not (4,049). Reserving more would only move cold experts away from helpers. When release 23.2 moved from this plan to the reserved one, one stream went from 136.1 to 131.0 tok/s (RUM36), so there is no reason to look for a smaller N.

The rule acts only where the start fails today. Layouts whose helpers all keep experts are planned as before.

### Step 2: a better first pool

The pool is `embedding + experts no helper holds / ranks + staging + margin`. Before round 1, bc-serve knows the second term (owner planner) and the margin (calibration). Embedding and staging come from the engine's plan. The named store's index is keyed by the static inputs, so the entry of an earlier measurement cannot be found once an input changes. A publishing start therefore also writes a record per configuration name, `cache/named-configs/pool-terms/<sha256(name)>.json`, holding the model digest and these two terms.

**When the prediction is used.** All of these must hold, else round 1 uses the configured pool as today:

- no stored plan is carried;
- the record can be read, and its model artifact is the one served now (another model has another embedding);
- both terms are present, not negative, and the sum does not overflow;
- the layout has helpers, or has no experts at all. An engine-only layout with experts needs either 0 or everything, which only the measurement decides (NCK27);
- the predicted pool passes the same free-memory check as a configured one.

The record is a hint only: it is in no plan key, manifest or provenance. Lab, quality and calibration runs do not write it. A failed write is one log line.

**When it is wrong.** Round 1 still derives the pool from its own measurement and measures again if the two differ. A wrong prediction usually costs what a wrong configured pool costs today. It costs one round more in one case: the configured pool was right and the old terms predict another. The number of pool changes keeps its present limit.

**When it is refused.** A start must not fail because of a prediction. If a round with the predicted pool is refused for its host pool, bc-serve goes back to the configured pool once and the prediction is off for the rest of this start. Only these refusals count:

1. `preflight_host_pool` refuses the pool, or the draft writer refuses it;
2. the writer reports a host pool shortage;
3. the measuring engine exits with its typed room refusal. Its one source is the engine's VRAM fit (static weights, staging and the expert floor); the floor follows from the host pool, so a predicted pool can cause it.

They get their own exception type. A cancelled start, a refused power setting, changed inputs and every other failure end the start as today.

**State to reset together.** `measured_pools`, `measuring_pool`, `host_pool_limit_mib` and the pool line in `round_options`. Today the two restarts (after a refused reservation and after a refused stored plan) reset `measured_pools` but not `measuring_pool`. One function sets all of them, and all three restarts use it.

### Not done: accept a slightly smaller reservation

The earlier idea was to skip the round that corrects 746 reserved experts to 737. That case came from a cache of 1.4 million tokens. With 524,288 tokens the production layout no longer reaches it. The totals of the two rounds also differed a little (one expert, 2.5 MB), so equality could not be shown without a tolerance.

## Code Samples & Guidance

The first pool is taken inside the planning loop, after the first draft: that draft has already planned the owners, so no second probe is needed. `write_pool_terms`, `read_pool_terms` and `pool_terms_path` are in `stored_manifest_cache`; `expert_bytes_outside` is shared by the manifest writer and the P1 producer; `HostPoolRefused` and `restart_with_pool` are in `session.cpp`.

Numbers to use in tests: embedding 1,271,398,400, experts 10,262,336,264, staging 10,920,448, margin 1,024 MiB, one rank gives 12,034 MiB. Two ranks of qwen4-tp2-xtx-iq8r: 1,017,118,720, 32,715,571,200, 17,630,208 give 17,611 MiB.

## Files

- `engines/radiance/components/serving/session.cpp`: the check before a reservation, the predicted first pool
- `engines/radiance/components/serving/stored_manifest_cache.{h,cpp}`: the per-configuration record of the two terms
- `engines/radiance/components/serving/manifest_writer.{h,cpp}`, `v2/p1_producer.cpp`: the byte count of experts without a helper becomes a shared function
- Tests: `session_test.cpp`, `stored_manifest_cache_test.cpp`

## Validation

Without cards, with the fake engine of `session_test.cpp`. Count the measuring starts:

| Case | Expected |
|---|---|
| N leaves one helper with no experts, wrong first pool, no entry | 2 rounds, no WARNING, no reservation in the manifest |
| the same, compared with main | the same owner map, pool and memory plan |
| N leaves every helper with experts | as main |
| the owner probe throws | as main |
| entry with another key, right terms | 1 round for an unreserved plan |
| configured pool wrong, old terms wrong too | 2 rounds, as main |
| configured pool right, old terms predict another | 2 rounds where main has 1; the plan equals main's |
| entry of another model, damaged, negative or missing terms, or no entry | as main |
| engine-only layout with experts | the first pool is as on main |
| predicted pool above free memory | the first pool is as on main |
| predicted pool refused by preflight, by the writer, or by the measuring engine (three cases) | one retry with the configured pool, then as main |
| the configured pool is refused after that | the start fails as on main, no further retry |
| cancelled, power refused, or inputs changed in the predicted round | ends at once as on main, no retry |
| reservation refused after a predicted pool | restarts with the configured pool; `measuring_pool` and `measured_pools` agree |
| a stored plan that is reused | no probe and no prediction |

**On cards:** one fresh start of flashnext-4gpu. Two rounds at most, the same helper counts as today (9,723 / 9,723 / 1,583), and one finished request.

## Effort & Risk

Small. The served plan does not change, so there is no speed to measure.

- The probe could leave files or take a card. It uses the draft writer, which does neither; a test checks the run folder.
- A stale entry could steer more than the first pool. Only two numbers are read from it.

## Standards



## Acceptance Criteria

- [x] A fresh start of flashnext-4gpu measures at most twice, and once when the configuration's record predicts the pool correctly.
- [x] A wrong prediction costs at most one round more than main, and never fails a start that main would complete.
- [x] No `engine_first_fallback` warning on that start.
- [x] The served plan is the same as before the change.
- [x] No rule reads a model or layout name, and no new constant.

## Notes

No work at first (team lead, 2026-12-23). Later the same day the lead asked for the plan: predict the host pool from measured inputs before round 1, and accept a small engine_units refinement without another full round, derived from the held count with no literal tolerance. Each round takes about 55 s even when the files are already cached.

Recorded first as RSC50; renumbered because another open change takes that ID.

2026-12-25, bigcherry-3: designed from the logs of the starts on 23 to 25 December; no new runs. Two causes found: the reservation that leaves a helper empty (rounds 3 to 5) and the first pool (round 1). The second point of the lead's request, accepting a small correction of the reservation, is dropped; the reason is in the design.

**Closed, 2026-12-26 (#3804).** `flashnext-4gpu` from an empty work root: 2 measurements and 220 s, where the release took 5 and 421 s; the next start 1 measurement and 145 s. Log and receipt name the reason (helper 2 would own no experts), no `engine_first_fallback`, the owner map, the host pool of 12,034 MiB and the cache bytes as before, a right answer, no fault. The first card start of the change failed: the planner accepts an empty helper under a tail placement, so the check now reads the drafted owner map, with a test on the real planner. The other rows of the table are covered by the component tests.

## Change Log

- 2026-12-23T22:50:03.083505+00:00 (created-by): Created by bigcherry-4
- 2026-12-23T22:50:08.659232+00:00 (updated-by): Updated: section:description, section:notes
- 2026-12-25T11:16:05.998492+00:00 (updated-by): Updated: section:title, skill='intermediate', section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-25T11:16:06.086231+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:17:50.340865+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-25T13:07:03.436612+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:files, section:acceptance_criteria
- 2026-12-25T14:45:49.337564+00:00 (updated-by): Updated: section:steps
- 2026-12-26T11:31:01.957826+00:00 (state-transition): State: pending → completed
