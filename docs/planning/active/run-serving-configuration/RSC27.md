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

## Notes



## Change Log

- 2026-11-29T23:54:43.908416+00:00 (created-by): Created by agent
- 2026-11-29T23:55:01.011177+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria
