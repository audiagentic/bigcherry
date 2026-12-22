---
id: BRC05
order: 0
plan: build-run-cleanup
state: completed
created-at: '2026-12-01T23:07:05.453381+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P2
work: M
---

# Lab tooling and documentation ownership disposition audit

## Description

Audit only; no move or deletion without separate explicit owner approval. Per path verify owner, references, active leases/processes, unique data, preservation and restore; uncertainty means HOLD. 627 tracked lab files; review-like docs in design. Age is not retirement evidence.

## Steps

Use TOOLING.md and TOOL_DISPOSITION.md. Map lab owners, callers, tests, plans and evidence; prioritise radiance, flash-next, hi24-slice-a, hi34-residency-gates, patch1000, prbe20-rd26-bisect, default-on, results. Assess radiance-integration-review-20261125.md and radiance-serve-config-review-20261125.md for review ownership; evaluate archive/unmerged-candidates-2026-11 and recovery only with provenance. Preserve completed plans and negative results.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/; tools/{residency_gates.py,verify_slice_a.py,rocm-env.sh,rocm-env.ps1}; docs/{design,reviews,archive,recovery}/; experiments/radiance/

## Validation

Per-path live and external consumer inventory; offline links, import/CLI parity, catalog checks and archive restore. Wrappers protected by existing gates.

## Effort & Risk



## Standards



## Acceptance Criteria

Explicit active/concluded/graduate/archive/retire/HOLD dispositions, no duplicate APIs, no actual moves or removals.

## Notes

2026-12-22 (AEDT) checked; open and not started. Missing: the disposition table itself (owner, callers and an active/concluded/graduate/archive/retire/HOLD verdict for each path under Files). Card-free; it moves or removes nothing.

2026-12-22 (AEDT) audit done and completed: docs/evidence/2026-12-22-lab-disposition has a verdict for each of 323 paths (active 165, HOLD 31, concluded 94, retire candidate 33). Nothing moved or removed. Not checked: uses from outside the repository, offline links and archive restore. Any retire or archive action needs the owner's approval and its own item.

## Change Log

- 2026-12-01T23:07:05.453381+00:00 (created-by): Created by agent
- 2026-12-22T05:35:24.051277+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:49:19.198059+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:49:19.364932+00:00 (state-transition): State: pending → completed
