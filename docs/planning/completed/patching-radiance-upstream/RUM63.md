---
id: RUM63
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-20T21:02:48.672753+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-2
work: S
priority: P1
---

# Bump branch gate: patch metadata lint and tests pass before a bump PR is pushed; reconcile the two patches that no longer anchor

## Description

On 2026-12-21 the bump branch (node/bump-port-ts3, PR #3258) fails patch-lint (exit 1) and five patch tests (test_cli_patch_lint_gates x3, test_unit_ownership x2); the PR's CI shows the same failures from an earlier push. Causes: rad0112 to rad0116 declare no units and no architectures in patch.toml (rad0117 declares common where it touches qwen4exp_fp8); rad0113 to rad0117 SUMMARY.md lack the Status and Plan item header; r4d_gemm_i8a8 (four layers) and r4d_moe (two) are not in patches/unit-sharing.toml; libr3d-bc rewrite names (kpar_mma11_128, kpar_mma_128, kpar_wmma11_128, __attribute__, kDropAhead) lack the layer suffix. Separately, pin-bump reports rad0044 (rp-fused, arch/common/rad_block_moe_q.h) and rad0077 (karg-shadow-apply, core/engine_bringup.cpp) as not anchoring on 2.11.0; neither has been re-anchored since 2.8.0.

## Steps

1. Fix the metadata so patch-lint exits 0 and the five tests pass (fill units and architectures, SUMMARY headers, unit-sharing entries with reasons, naming exceptions or suffixes). 2. Decide rad0044 and rad0077: re-anchor, or retire; rad0044 is the route record and replay patch, so check what scoring and A/B tooling needs it before retiring. 3. Run patch-lint, tools/tests/patch and tools/tests/test_docs_catalog.py before every push of a bump branch; add them to the pin-bump orchestrator's check list (RUM59) so one round reports every failure.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

python -m bigcherry patch-lint exits 0; python -m unittest discover -s tools/tests/patch passes; PR #3258 CI offline-patch and core-offline are green.

## Effort & Risk

Small; the metadata work is mechanical. rad0044's anchor needs a read of upstream's rewritten MoE block.

## Standards



## Acceptance Criteria

Bump PR CI green on the patch checks; rad0044 and rad0077 each re-anchored or retired with the reason recorded.

## Notes

The worktree is the lead's (node/bump-port-ts3); this item records the work, it does not edit that branch.

2026-12-22 (AEDT) checked on main (d77d14a54); left open.
Met: patch-lint exits 0; tools/tests/patch: 1557 tests OK (5 skipped); PR 3258 is merged with offline-patch and core-offline green; rad0044_expert_route_record_replay passes patch-compose-check (--compile none) on the serving chain.
Not met: rad0077_aql_karg_shadow is neither re-anchored nor retired. patch-compose-check fails: edit karg-shadow-apply matches 0 times in core/engine_bringup.cpp (anchor log_rank_tags(cfg_.tp > 1);), so the rsc26 experiment does not compose on 2.11.0. Missing: re-anchor it or archive it with that reason.

2026-12-22 (AEDT) closed. rad0077_aql_karg_shadow re-anchored (karg-shadow-apply now anchors on the tp > 1 rank-tag line of engine_bringup.cpp; karg-shadow-play indentation fixed) and passes patch-compose-check --compile none on the serving chain; it stays as the GLM12 diagnostic and has not been compiled or run. rad0044 passed the same check earlier. On the branch: patch-lint exit 0, tools/tests/patch 1693 passed, 5 skipped.

## Change Log

- 2026-12-20T21:02:48.672753+00:00 (created-by): Created by bigcherry-2
- 2026-12-20T21:03:44.233828+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-22T00:19:01.486806+00:00 (updated-by): Updated: section:notes
- 2026-12-22T01:59:00.500380+00:00 (updated-by): Updated: section:notes
- 2026-12-22T01:59:08.373321+00:00 (state-transition): State: pending → completed
