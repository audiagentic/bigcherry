---
id: RSC36
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-04T14:55:04.521868+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
---

# Remove MemFree admission floor while preserving pin and available limits

## Description

Remove MemFree constraints from native ledger, pool preflight, live room and engine plan checks; retain observational host fact; update registry and serving reference.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/serving/{ledger.cpp,resources.cpp,bc_plan_check.cpp,v2/p1_live_room.*,serving_test.cpp,resources_parity_test.cpp,v2/p1_live_room_test.cpp,contract/serving.toml}; docs/design/serving-manifest-v2/serving-fields.md; docs/reference/engines/radiance/SERVING_MANIFEST.md; engines/radiance/configs/README.md

## Validation

PASS: full serving CTest 43/43 (143.48s), assertions enabled, all descriptor targets built. Actual host_ledger regression admits MemFree=1 MiB and refuses low MemAvailable/pin cap. Resources parity with low MemFree and live-room tests pass. Masked core/lab 1220 passed, 19 skipped, 435 subtests (182.33s); touched catalog 76 passed, 18 subtests; final docs 4 passed; engine plan flags warning-as-error compile/run 1 passed. Production ledger/sizing receipt auto=31327 MiB, total pinned=98693 MiB < computed driver cap=188515 MiB; sampled host room=73201 MiB, transient live GTT/cgroup constraints still apply. Logs artifacts/logs/manual/drop-memfree/. No GPU per brief; lead owns post-release Gate E.

## Effort & Risk



## Standards



## Acceptance Criteria

Net code decreases; low MemFree admits while low MemAvailable and pin cap refuse; auto KV remains bounded by existing room and pin cap; commit locally only.

## Notes

Initial full CTest revealed removed-limit count assertion and old-source parser contract mismatch; removed count assertion, selected preserved source matching component upstream fe12b49a. New admission regression corrected to test ordinary refusals independently of overflow-only helper. Production changes +31/-45 including docs/tests, net -14 lines. Commit only; no push per brief.

Final scoped implementation +31/-45 lines net -14, no heuristic/settings added. Ledger event recorded; sync_ledger valid. Local commit only as instructed. Initial failed test receipts retained; final full suite clean.

## Change Log

- 2026-12-04T14:55:04.521868+00:00 (created-by): Created by agent
- 2026-12-04T14:55:26.162763+00:00 (state-transition): State: pending → in_progress
- 2026-12-04T15:05:29.076477+00:00 (updated-by): Updated: section:files, section:validation, section:notes
- 2026-12-04T15:08:14.316068+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-04T15:08:19.294476+00:00 (state-transition): State: in_progress → completed
