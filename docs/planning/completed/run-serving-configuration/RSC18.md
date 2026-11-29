---
id: RSC18
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-27T03:42:08.275428+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Shared KV under pressure: verify the existing scheduler with focused tests

## Description

Revised 2026-11-29. Radiance 2.3 already has live block accounting, window recycling and prefix reuse, fit checks, demand-based growth, bounded eviction and preemption, the prefill governor (rad0036) and occupancy metrics. This item verifies them with small card-free tests and changes code only for a demonstrated defect. It adds no queue, allocator, telemetry path or mode, and leaves the prefill room gate at its default (off): turning it on changes admission and first-token time. It is expected to add no KV capacity. One review concern is largely ruled out by reading the pin: the running scheduler treats any negative result of ensure_from as pressure, but KVManager::ensure returns only OK, FULL or NOTFOUND, so no device error reaches that loop through it; NOTFOUND there would be a bookkeeping bug, worth an assertion-level test only.

## Steps

1. Run the existing memory, scheduler and paging-fence tests; add only the missing deterministic cases: mixed lengths, prefix copy-on-write, window wrap, cancellation, several page groups, and two requests needing 5 and 1 pages at block size 16.
2. Confirm the NOTFOUND case cannot be reached from the running loop; fix only if a test shows eviction or lost state.
3. Test page conservation across usable, held, lent, cache-only and backed pages with existing metrics.
4. Any correction adds no per-step scan, allocation or synchronisation, and is accepted by same-day mirrored pairs.
5. Close with the test results.

## Detailed Solution & Technical Design

The earlier design (new shared mode, forced prefill room gate, added telemetry and rollback machinery) is withdrawn; see Steps. Relevant code: core/mem/kv.cpp, core/sched/scheduler.cpp and the existing memory, scheduler and paging-fence tests.

## Code Samples & Guidance

None; the withdrawn contract samples no longer apply.

## Files



## Validation

Card-free: the upstream sched, mem, kv_window and paging_fence test programs built host-only on the patched source and run by hand with an asserting case for a changed behaviour (managed builds set RAD_BUILD_TESTS=OFF, so CI does not run them), plus the BigCherry patch mechanics tests in tools/tests, which CI runs. Same-day mirrored pairs only if scheduler code changes.

## Effort & Risk

No new scheduler, allocator or telemetry stream. Ragged tables/dynamic state only if measured dominant, with separate ABI/lifetime review.

## Standards



## Acceptance Criteria

The focused tests pass; a long request progresses while short ones do, with no lost live page or invalid shared reference; any code change shows no reproducible slowdown in same-day pairs.

## Notes

RSC16 second design review/code guide H: existing Scheduler::init/add_locked/fresh_prefill_can_fit already use actual context/prompt demand. Audit first, make only proven corrections. can_grow vs ensure runtime-window geometry diverges; verify or share read-only demand helper, preserve COW and elastic semantics. Explicit context overflow vs transient pressure, no silent truncation in new contract. Keep rad0036/rad0028 dependencies.

Consolidated cleanup I4: metrics and demand accounting belong here; RHP16/20 live placement remain separate.

Fourth review guide J2/J4: explicit minimum is packed capacity, not arbitrary mixed workload guarantee. Account actual sum of per-session rounded pages, sharing/COW and progress; preserve legacy flex and distinguish backed vs reserved, actual recallable. Reuse existing cache_only_blocks counters.

Guide K2/K5/K6 replaces old assumption can_grow lacks window cap: 2.3 adds native cap and runtime window geometry; verify real keep_from versus ensure. Pass 0 recycles and pass 1 recalls, so do not require global transaction rollback if safety/retry proven. Native Fleet wait and transfer fences must survive. No second scheduler, demand gate, metric stream or blanket ABI redesign.

Readiness review guide L4: native prefill_room_gate defaults false; resolve on only in shared mode, reject explicit off. Reuse scheduler; runtime reference-plus-ring is not a bounded lookback window and is deferred in shared mode. Validate generation L-1 plus 1, L prompt refusal, exact-L embeddings, speculation guard; running ensure_from currently drops actual status (distinguish FULL from other errors, preserve native fatal/fence policy). No unconditional rollback or alternate scheduler.

RV4754: full new-mode admission/metrics follows RSC17 after baseline. In bump preserve existing actual-demand growth, prefix-aware governor and failure/progress/rollback tests; fix proven legacy defects only. Do not introduce unconditional room-gate or new L/S/C mode.

Runs after RSC17 steps 1 and 2.

2026-11-29 steps 1-3 run card-free on the patched source (docs/evidence/2026-11-29-rsc18-scheduler-tests): sched, mem, kv_window and paging_fence programs pass. Step 1: only the 5+1 page case at block 16 was missing; added in scratch, passes. Step 2: NOTFOUND is unreachable from the running loop by reading; but the item's premise is wrong, ensure also returns the loan reclaim's error (RAD_E_DEVICE where the cache lends), and a probe shows the running loop treats it as a full pool: evicts cached prefixes, preempts a healthy request and fails the request as KV exhausted, losing the error. No code changed; lead decides. Step 3: block conservation covered by two randomized tests; physical backing of elastic pools not covered card-free. These tests are not in CI (managed builds turn upstream tests off).

2026-11-29 lead decided to fix the lost error: rad0073 (experiment growth-error-status until promoted) treats only RAD_E_FULL as KV pressure in the running loop; any other status fails that request with it and takes nothing from the cache or another request. Asserting sched_test case fails before and passes after (run by hand, not CI). Same-day mirrored flashnext-4gpu pairs level (docs/evidence/2026-11-29-rsc18-growth-error). Open: carrying on after a loan recall fails with a device error is not shown safe (as before the patch); four optional-work callers of ensure_from still skip on any negative status.

2026-11-29, ENG09 baseline: compare any scheduler or KV change with the 2.3 TP3 and Flash-Next baselines in docs/evidence/2026-11-29-tp3-27b-baseline-2030.8 and 2026-11-29-eng09-2.3-baseline.

2026-11-29 (docs/evidence/2026-11-29-rsc18-tp3-cohort): mirrored three-card TP3 scheduler/decode cohort (lane builds without and with rad0073, long-q8 config, bf16_i8, stock, A B B A): level (decode 20.30/20.30 ms/step at 1 stream, 36.65/36.60 at 8; concurrent and decoders-beside-long-prompt cells within the control arms' spread; all rounds completed). The two rad0073 cases are in the host-only scheduler gate (tools/lab/radiance/scheduler_burst.cpp), which radiance-build.yml now runs on each built source; the device-error case fails without rad0073 and passes with it. The upstream sched, mem, kv_window and paging_fence programs in full, and the 5+1-page mem case, still do not run in CI. Not shown, as before: that serving on after a loan recall fails with a device error is safe; four optional-work ensure_from callers skip on any negative status.

## Change Log

- 2026-11-27T03:42:08.275428+00:00 (created-by): Created by agent
- 2026-11-27T03:47:57.369602+00:00 (updated-by): Updated: section:notes, section:steps
- 2026-11-27T03:49:13.270930+00:00 (updated-by): Updated: section:notes
- 2026-11-27T04:00:52.358563+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:effort_risk, section:notes
- 2026-11-27T04:01:25.833107+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-11-27T04:18:47.331154+00:00 (updated-by): Updated: section:notes, section:validation
- 2026-11-27T07:13:21.540426+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-11-27T07:29:29.417425+00:00 (updated-by): Updated: section:notes, section:validation
- 2026-11-27T07:30:36.115403+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:12:50.065161+00:00 (updated-by): Updated: section:notes

## Notes Append

2026-11-28 narrowed after the 2.3 re-evaluation (see RSC16): test-first verification of the existing KVManager and Scheduler (blocks_still_needed, refill_cap, ensure_admission, can_grow): mixed lengths, shared prefix/COW, window recycling, exhaustion, failure and retry, cancellation, bounded progress. Change code only where a test fails; the one known suspect is the running ensure_from path treating a non-capacity allocation failure as RAD_E_FULL. The prefill room gate (default off) is the one performance exception: enabling it in shared mode needs a targeted throughput/TTFT/concurrency comparison; otherwise no serving A/B. Closes without code if the existing runtime passes.
- 2026-11-28T12:55:32.616312+00:00 (updated-by): Updated: section:notes_append
- 2026-11-28T20:10:54.586977+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:acceptance_criteria
- 2026-11-28T20:11:21.427462+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-11-28T21:11:08.380485+00:00 (updated-by): Updated: section:notes
- 2026-11-28T22:48:47.106295+00:00 (updated-by): Updated: section:validation
- 2026-11-28T23:45:26.340263+00:00 (updated-by): Updated: section:notes
- 2026-11-29T01:00:50.299813+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:42:50.998786+00:00 (state-transition): State: pending → in_progress
- 2026-11-29T03:07:53.421491+00:00 (updated-by): Updated: section:notes
- 2026-11-29T03:20:00.444910+00:00 (state-transition): State: in_progress → completed
