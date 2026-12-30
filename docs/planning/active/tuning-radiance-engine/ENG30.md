---
id: ENG30
order: 37
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:37:04.597637+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P2
---

# 1. Baseline Qwen4 TP3 and map every optimization

## Description

First stage of [ENG29](ENG29.md). Qwen4 production already uses whole experts (86/86/84), with two XTXs holding attention and an R9700 with no KV. Preserve this as the incumbent. Verify the composed recipe and active device rows because historical patch notes refer to earlier releases.

## Steps

1. [ ] Pin the released and development build identities, model digest, heat, topology, software versions and power profile. Start from qwen4-tp3-iq8r. Make a lab-only control with a 32,768-token shared INT8 pool, one client, drafting and prompt lookup off, fixed batching, no host KV or moves. Record other unavoidable differences from production.
2. [ ] Generate the feature inventory from the serving contract, recipes, component descriptors, feature report and actual startup receipts. Give each feature a stable ID, code owner, default, dependencies, eligible formats and architectures, old activation proof, new hook, negative test, reference, performance measure, evidence path, stage and disposition. Include interactions, refused configurations and unsupported rows. Distinguish production, lab, proposed and superseded features.
3. [ ] Run the shipped layout unchanged as a sanity check, then record cold and warm short writing, code and near-32K retrieval in the controlled layout. Use one fixed synthetic route corpus for cross-engine checks. Record each card's weights, rank geometry, cache, resident and missing experts, host pool and actual kernels.
4. [ ] Identify the fastest correct existing arm by workload. Record why any historical case cannot be compared. Repeat this inventory diff at every stage so new enhancements cannot escape the migration.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

layouts/radiance/production/qwen4-tp3-iq8r.yaml, engines/radiance/recipes.toml, components under engines/radiance, patches rad0016–20, rad0101 and rad0153, docs/reference/engines/radiance/BIGCHERRY_FEATURES.md, tools/lab/radiance/comparison_gate.py and gate_e_load.py.

## Validation

Use ENG29 comparison rules. Verify every layer covers each of the 256 experts once before replication. Exercise wrong splits, stale plan keys, absent device rows and the current unequal vocabulary spans. Check that pinned host and device allocations reconcile with live readings.

## Effort & Risk



## Standards



## Acceptance Criteria

Baseline artifacts are replayable, supported routes pass, and every applicable feature has an assigned gate. No production edits. Publish the inventory with the baseline for ENG31.

## Notes

30 December. [Qwen4 controls](../../../evidence/2026-12-30-integrated-qwen/README.md) measured on 2140.7.1. All 41 catalogue IDs assigned to first gates, with receipts where present. Still need per-device kernel coverage and memory reconciliation, negative rank and cache tests and activation evidence before closing.

## Change Log

- 2026-12-30T21:37:04.597637+00:00 (created-by): Created by agent
- 2026-12-30T21:43:36.506077+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T22:03:21.397599+00:00 (updated-by): Updated: section:notes
