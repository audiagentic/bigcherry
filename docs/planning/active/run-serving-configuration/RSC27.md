---
id: RSC27
order: 0
plan: run-serving-configuration
state: pending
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

## Change Log

- 2026-11-29T23:54:43.908416+00:00 (created-by): Created by agent
- 2026-11-29T23:55:01.011177+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-30T10:19:39.769039+00:00 (updated-by): Updated: section:steps
- 2026-11-30T10:41:14.758220+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9833
- 2026-12-18T08:48:00.107639+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-22T09:11:34.054892+00:00 (updated-by): Updated: section:notes
