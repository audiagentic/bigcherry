---
id: RSC27
order: 0
plan: run-serving-configuration
state: deprecated
created-at: '2026-11-29T23:54:43.908416+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# First-run live-placement calibration: a normal start with no matching record creates one from live traffic

## Description

Owner 2026-11-30: first-run calibration is part of the 2.3 release (REL01). Split from RHP16 so the release does not require RHP16's other scope (derived policy constants). When no saved record matches the model and cards, a normal start collects from live traffic, stores the record in the work root and uses it on a later start. It never blocks a start and needs no separate calibration run. State today: the in-session code merged (#1375, #1381, #1384) but nothing sets WriteRequest.auto_calibrate or Session::calibration_ingest_store; it has not run on 2.3 and it is not established that ordinary traffic yields a complete record.

## Steps

bigcherry-2, after RSC26 (1)-(3):
1. Read the merged in-session code (#1375, #1381, #1384) and write down what a normal start lacks: WriteRequest.auto_calibrate and Session::calibration_ingest_store are never set.
2. A normal start with no matching record in <work-root>/live-policy-calibration.toml sets them: collection runs from live traffic, the record is written atomically into the work-root store when complete, and the next start uses it. A start never waits for it or is refused for lack of it; status says collecting / stored / in use.
3. Completion comes from the collector's own criteria (no hand-picked thresholds); a start that stops before completion keeps nothing partial.
4. Card-free tests with the fake engine: no record -> collecting; completed -> stored; next start -> in use; malformed store -> refused with the reason, start continues without it.
5. On cards: from an empty work root, start Flash-Next, send ordinary requests until the record is stored, restart, confirm it is used; one short lease.
The 2026-11-19 stored record stays for this host.

0. Before everything above, make a fresh calibration completable (moved here from RUM57, which is parked). `tail_lane_service_ns_per_s` and `tail_lane_row_ns` are required, but on the native helper path nothing feeds `LaneServiceSource`, and without CP profiling each sample reads 0. Take only the timing part of closed PR #3228 (refs/pull/3228/head, 70eaaed2a) onto a fresh branch:
   - finished large-lane samples feed `LaneServiceSource` (time and routed rows);
   - the helper sets `RADIANCE_AQL_PROFILE` itself when the policy is enabled, as bc-serve strips that name.
   About 60 lines of code. It conflicts with main in `worker_lanes.h` and `component.toml`, and RSC56 step B edits the same file, so it goes after step B merges. Do not turn live moves on.
   Card-free: the PR's effect test, plus a test in which recorded lane samples leave `calibration_missing_planner` empty and one in which no samples leave exactly these two names. Card, after Qwen4 is closed: one `bc-serve calibrate` start of flashnext-4gpu into a scratch store; pass is a stored record that `bc-serve explain` selects. A plain start must keep its prequeue and its step time.

## Detailed Solution & Technical Design

Wire a normal start to a writable store in the work root; atomic writes; say in status whether a record is being collected, stored or in use, and why movement is off. Power profile stays out of the key. Do not hand-pick completion thresholds. Shipping this host's record as a seed for matching hardware is an option, not decided.

## Code Samples & Guidance



## Files



## Validation

Card-free tests of store creation, ingest and reuse; on cards, a start from an empty work root collects a record from ordinary requests and the next start uses it, with reply quality and speed compared with movement off.

## Effort & Risk



## Standards



## Acceptance Criteria

From an empty work root, ordinary use produces a stored record without a calibration run, the next start uses it, and no start is refused or delayed for lack of one.

Conditional whole-helper heat derive gate: first start measures, restart reuses, no hand-written heat path, rate within noise of hand-measured heat. Reopen only when a whole-helper layout matters. Nonblocking live calibration stays independent.

## Notes

the REL02 carry review: #1974 explicitly moves first-run calibration to REL02, overriding earlier 2.3 wording. Reuse existing in-session collector/store; normal start missing matching record must be nonblocking, status and terminal receipt distinguish collecting/stored/in-use, incomplete record not reused. Use fake-engine tests, then combine empty-work-root FlashNext start/ordinary traffic/restart with final installed checks where possible. Preserve exact model/device/placement and effective seed identity.

2026-12-18: absorb RHP27; applicable historical steps/validation apply, no pass claimed.

2026-12-22 (AEDT): live moves are off by default until they pay (RUM57). This item stays open and waits on RUM57.

2026-12-26, owner of the calibration fault: a fresh calibration on the native helper path cannot complete (LIVE_PLACEMENT.md). RUM54 found it, RUM57 took it over and is deferred, so no open item had it; it is step 0 here. With PR #3228 a fresh calibration completed 14 of 14 quantities on flashnext-4gpu. RUM54's other design (remove the effect stage) stays the alternative if the timing costs a plain start anything. No serving start is affected today: live moves are off by default, and complete stored records still apply. The fix gives no speed by itself. No card time before Qwen4 is closed.

2026-12-26, scope: calibration and live moves concern helper cards only. Between tensor-parallel ranks experts are assigned by number, never by use. For NemoChonk that is RSC53 (step 1 measures a reordered container, step 3 would add the order from a heat file); it is not built. RHP17's speed-aware solver was closed without being built.

2026-12-27, closed as not needed. It serves live expert moves, which are off by default because they do not pay. Nothing of it was built. The fault it would repair, a fresh calibration that cannot finish on the native helper path, is described in `docs/reference/engines/radiance/LIVE_PLACEMENT.md`; step 0 above is the repair. Take it up again only if live moves are switched on.

## Change Log

- 2026-11-29T23:54:43.908416+00:00 (created-by): Created by agent
- 2026-11-29T23:55:01.011177+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-30T10:19:39.769039+00:00 (updated-by): Updated: section:steps
- 2026-11-30T10:41:14.758220+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9833
- 2026-12-18T08:48:00.107639+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-22T09:11:34.054892+00:00 (updated-by): Updated: section:notes
- 2026-12-26T01:08:46.014680+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-27T12:20:41.564281+00:00 (state-transition): State: pending → deprecated
