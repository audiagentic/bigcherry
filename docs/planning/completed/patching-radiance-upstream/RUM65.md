---
id: RUM65
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-21T21:42:52.669271+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Port surviving Radiance patches and extensions to 2.12.0 through pin-bump

## Description

After RUM64, execute phases 2 and 3 of the [2.12 plan](../../active/patching-radiance-upstream/RUM64-coverage.md). Keep one release identity across the production, diagnostic and experimental compositions.

## Steps

1. Run the tagged orchestrator on the bump branch. Record each typed stop, fix its owner, and resume the same run. Address owned origins and the manual anchors in plan order.
2. Minimize duplicate patches and update dependency edges, managed recipes, serving contract and metadata together. Use existing providers and keep model-specific options outside generic policy.
3. Prove all compositions and the complete runtime bundle. Keep proposed retirements reversible until RUM66 confirms behavior. Commit the generated release record and index before handoff.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/, config/release.toml, releases/, tools/bigcherry/engine_adapters/radiance_bump.py, tools/tests/, docs/reference/engines/radiance/

## Validation

Run the exact attachment, composition, plugin ABI and layout, component, CPU smoke and card-free gates in the plan. Repeat affected gates on every correction. Use a GPU lease for any device portion.

## Effort & Risk



## Standards



## Acceptance Criteria

Unskipped pin-bump PASS on the branch at the reviewed tag. All sources, registered packages and named experiments accounted for. Every archive has a successor or reason. No unresolved coupling, ownership, layout, packaging or test failure.

## Notes

The unskipped v2.12.0 orchestrator passed at e4513a491. See [production qualification](../../../evidence/RUM64/README.md#production-qualification-at-e4513a491) and the [70-package audit](../../../evidence/RUM64/patch-audit.md). All 20 experiments and five sources composed. The generated release record and index are in PR #3414. RUM66 retains ownership of the extended comparisons, including the two diagnostic helper jobs.

## Change Log

- 2026-12-21T21:42:52.669271+00:00 (created-by): Created by codex
- 2026-12-21T22:21:41.183490+00:00 (state-transition): State: pending → in_progress
- 2026-12-22T08:58:36.555127+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:58:42.238406+00:00 (state-transition): State: in_progress → completed
