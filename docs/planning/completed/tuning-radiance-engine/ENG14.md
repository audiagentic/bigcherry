---
id: ENG14
order: 0
plan: tuning-radiance-engine
state: deprecated
created-at: '2026-12-08T11:38:31.764497+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: persistent candidate recycling

## Description

Offline prototype independent; integration depends native tree verification.

## Steps

Bounded request-local prefix trie: token, parent, absolute position, source generation, age, score. Re-root on exact committed path, merge identical full prefixes, deduplicate/prune. Divergent-prefix tokens only hints for fresh verification; never reuse state based on token equality. Clear on request lifecycle; greedy first.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

CPU oracle and offline matched-context replay; test divergence, duplicates, rollback, isolation, bounds, cancellation, sampling admission; compare fresh-only at same node budget.

## Effort & Risk



## Standards



## Acceptance Criteria

No illegal state reuse, deterministic bounded memory and target correctness; measure candidate hits, accepted tokens/ms and overhead.

## Notes

Programme: ENG11–ENG17 / RSC37. Offline candidate-cache prototype independent; integration requires ENG12 correctness and ENG13 matched-context traces and budget controls. Hardware comparison uses ENG11. Unblocks ENG15 and recycling-specific ENG16; evidence feeds ENG17 and RSC37.

## Change Log

- 2026-12-08T11:38:31.764497+00:00 (created-by): Created by agent
- 2026-12-08T11:44:57.043068+00:00 (updated-by): Updated: section:notes
- 2026-12-09T05:54:19.088440+00:00 (state-transition): State: pending → deprecated
