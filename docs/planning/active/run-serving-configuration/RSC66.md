---
id: RSC66
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-28T05:38:22.592976+00:00'
breadth: ''
skill: ''
created-by: bigcherry-4
work: S
priority: P1
---

# A kept cache larger than the stop grace can write is saved before the engine is stopped

## Description

A defect of RSC38 (lead, 28 December). The engine writes its kept cache during its shutdown, inside the session's stop grace (60 s). To disk the write ran at 0.18 to 0.35 GiB/s on this host, so about 11 to 20 GiB fit; a larger one is killed mid-write and the conversations are lost.

## Steps

1. [ ] Owner: save before the stop, grace from its time, `bc-serve stop` waits; session tests with the fake engine; README.
2. [ ] One card check: stop the 27B through the front with the disk option; both saves in the log, the file loaded at the next start.

## Detailed Solution & Technical Design

No engine change and no new constant. The engine already has `POST /admin/prefix-cache/save`, which writes the file of `--prefix-cache-save` while it runs, into `NAME.tmp`, then renames it.

On a requested stop of a running engine whose kept file goes to the disk folder, the owner:
1. calls the save and waits for the answer. No stop deadline runs yet. If neither the file nor its `.tmp` appears or changes within the stop grace, it gives up (an engine that cannot save) and stops as before;
2. takes the time the save took: the size of this file and the rate it was written at, measured just now;
3. stops the engine with the stop grace plus that time, for the shutdown save, which adds the newest conversations that were only in card memory. Should that be killed anyway, the first file is still there (the engine replaces it only by rename).

The record states `saving_cache` with the seconds. `bc-serve stop` keeps waiting while the owner records that it is saving. The front already waits for the child to exit.

Cost: the file is written twice on such a stop. The RAM folder is unchanged.

## Code Samples & Guidance



## Files

- engines/radiance/components/serving: session.cpp, main.cpp (stop wait), session_fake_engine.cpp, session_test.cpp, README.md

## Validation

Session tests with a fake engine: a save slower than the stop grace ends with the file kept and the engine not killed; an engine that does not save is stopped within the grace; a kept file in the RAM folder is stopped as before. Then the card check of step 2.

## Effort & Risk



## Standards



## Acceptance Criteria

A kept cache whose write takes longer than the stop grace is loaded at the next start. No stop hangs on an engine that cannot save.

## Notes



## Change Log

- 2026-12-28T05:38:22.592976+00:00 (created-by): Created by bigcherry-4
- 2026-12-28T05:38:31.293319+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
