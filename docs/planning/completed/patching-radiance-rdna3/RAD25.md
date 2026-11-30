---
id: RAD25
order: 0
plan: patching-radiance-rdna3
state: deprecated
created-at: '2026-10-27T02:15:19.709939+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# moe-remote: small-lane blocking completion events instead of the in-burst yield loop

## Description

During a burst each small-lane thread yield-spins on done_sequence (~100% of a core per lane, worker_lanes.h run_small). Replace only the completion observation with hipEventBlockingSync|hipEventDisableTiming events, one per queued slot, recorded after lane_publish_done; keep request gates, queue depth, burst arming, queue count and lane classes unchanged. The historical -14% (feat/rad20-blocking-lanes) also had an idle armed stream wait (2.2x GEMV slowdown, FINDINGS), so it does not condemn events alone.

## Steps

1. Harness first: wake latency (completion -> CPU), CPU per thread, requeue gap, no model load.
2. Implement with slot-generation ownership (never re-record an outstanding event).
3. Stop path: release waits before any blocking sync.
4. A/B vs #427 build (4 rotated pairs, combine on), idle gate, per-thread CPU.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/moe-remote/{worker_lanes.h, moe_remote_gpu.h}

## Validation

No yield loop in the small lane; per-thread CPU near zero in decode; tg/pp within noise of the parent build; idle gate PASS; kill test PASS.

## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

Split out of RAD20. Reject if decode regresses materially even if CPU drops.

2026-10-27 RESULT (harness tools/lab/radiance/rad25-event-wake.cpp, runs rad25-event-wake-10271530 and later, branch feat/rad25-blocking-completion): at decode cadence (100/150/300 us between completions) every blocking variant keeps the lane thread at ~100% CPU, same as the yield loop; no variant starves the queue. Per-event hipEventBlockingSync is ignored (block = 100% at every period); only device-wide hipDeviceScheduleBlockingSync sleeps, and only after a fixed ~0.3-0.4 ms spin per wait in ROCr (lane CPU 61/33/18/10% at 0.5/1/2/4 ms periods). ROC_ACTIVE_WAIT_TIMEOUT=0 changes nothing (the spin is ROCr's, not ROCclr's); HSA_ENABLE_MWAITX keeps CPU time at 100% (cannot judge its power from CPU time; needs package power, PWR01). Conclusion: blocking completion events save no CPU in decode on ROCm 7.2; not adopted. Revisit only with a ROCr whose blocked-wait spin is configurable/shorter, or measure MWAITX package power under PWR01.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "CLOSE; no 14% regressions for unproven wake" was NOT applied; this item stays open. Why: docs/planning/active/patching-radiance-rdna3/RAD25.md:49-54 records that blocking HIP events saved no decode CPU on ROCm 7.2, so adoption is ruled out on present evidence. However docs/planning/active/run-power-efficiency/PWR03.md:18,56 still specifies before/after lane-yield work and says its comparison is most useful after RAD25; the requested no-dependent CLOSE gate is therefore not clear. Active items that reference this one: PWR03. Record the negative blocking-event result and resolve PWR03's explicit sequencing/reference before closing this item.

2026-11-27 power scope reconciliation: PWR03 is deferred, so it is no longer an active sequencing dependency. Its original notes remain in docs/planning/completed/run-power-efficiency/PWR03.md. Reassess RAD25 on its own evidence; no state change here.

2026-11-30 disposition: deprecated / measured NO-GO, not a successful production optimisation. PR #432 eea6dfb02 and archived raw summary (docs/evidence/2026-11-17-work-root-results/runs/rad25-event-wake-10271530/summary.txt) show yield vs block lane CPU 100 vs 99.9, 100 vs 100, 100 vs 100 percent at 100/150/300 us; the 100 us block arm records two starved requests, so the earlier blanket no-starvation wording is not valid for every arm. Current worker_lanes.h retains done_sequence yield observation. Preserve lab code and results. RV4692/PWR03 deferral removes former sequencing blocker. Re-enter only if changed ROCr blocked-wait semantics/configurability or independently measured CPU package-energy opportunity warrants a new experiment, with matched cadence, wake/CPU/energy, stop/kill, idle and serving regression gates. No MWAITX/package-energy pass claimed; PWR01/PWR03 own energy, RAD26 remains independent request-wake work. See RV4787.

## Change Log

- 2026-10-27T02:15:19.709939+00:00 (created-by): Created by agent
- 2026-10-27T04:44:03.072985+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:24:10.742283+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4692
- 2026-11-26T23:20:14.022777+00:00 (updated-by): Updated: section:notes
- RV4787
- 2026-11-30T00:43:50.097759+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:48:00.900758+00:00 (state-transition): State: pending → deprecated
