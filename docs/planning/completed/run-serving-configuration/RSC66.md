---
id: RSC66
order: 0
plan: run-serving-configuration
state: completed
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

1. [x] Owner: save before the stop, grace from its time, `bc-serve stop` waits; session tests with the fake engine; README.
2. [x] Card check: a swap of the 27B through the front with the disk option, the stop grace lowered to 5 s; both saves in the log, the file loaded at the return.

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

- Component tests of the lane build pass, including `kept_cache_saved_before_stop`: a save and a shutdown slower than the grace end with the file kept; an engine that cannot save is stopped after the grace; a kept file in RAM is stopped as before.
- Host suites: 7247 passed, 119 skipped, 0 failed.
- Card check (28 December, four cards under the gpu lease, stock power): 27B with `x-bigcherry.limits.stop-grace-s: 5`, `--keep-cache disk`, swapped to NemoChonk and back. The 2.3 GiB file took 11.6 to 17.8 s a save; it was loaded at the return (0.8 s) and 24,000 of 24,042 prompt tokens were cached. No GPU process remained.
- Limit: at the lowered grace the closest shutdown save had about 2 s to spare; with the default 60 s the margin is 60 s on top of the measured time. A shutdown save that is cut off leaves the first file.

## Effort & Risk



## Standards



## Acceptance Criteria

A kept cache whose write takes longer than the stop grace is loaded at the next start. No stop hangs on an engine that cannot save.

## Notes



## Change Log

- 2026-12-28T05:38:22.592976+00:00 (created-by): Created by bigcherry-4
- 2026-12-28T05:38:31.293319+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-28T06:11:31.211679+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-28T06:11:33.374280+00:00 (state-transition): State: pending → completed
