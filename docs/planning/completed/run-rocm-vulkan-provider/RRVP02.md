---
id: RRVP02
order: 6
plan: run-rocm-vulkan-provider
state: superseded
created-at: '2026-09-09T10:59:48.032974+00:00'
breadth: ''
skill: advanced
created-by: capability-rebaseline-v3
work: L
priority: P2
---

# HIP/Vulkan provider and capability probing

## Description

Resume and prioritise the minimum probe needed for the dev comparison: Vulkan loader, selected ICD/driver, API version, physical device/PCI identity, subgroup, integer-dot, fp16/bf16 and cooperative-matrix capability.

## Steps

1. Separate compiler-supported shader features from runtime device/ICD features.
2. Capture RADV versus AMDVLK deterministically.
3. Capture GGML_VK_DISABLE_* overrides affecting executed kernels.
4. Keep device ordinal out of canonical identity; retain PCI/device identity.

## Detailed Solution & Technical Design

Use sorted canonical serialization and blake2b bigcherry/backend-stack/v1 fingerprint. Keep semantic software identity separate from capability and provenance; HIP captures HIP/rocBLAS/hipBLASLt/CK, Vulkan loader/driver/ICD/extensions/features/subgroups/coopmat/compiler.

## Code Samples & Guidance



## Files

tools/bigcherry/backend/{stack,hip_probe,vulkan_probe}.py and backend tests.

## Validation

RADV/AMDVLK differ; visibility reorder does not alter physical identity; capability changes remain observable.

## Effort & Risk

M / medium.

## Standards

Capability rebaseline v3 REVIEW_PROTOCOL.md; preserve historical provenance.

## Acceptance Criteria

Canonical software identity is backend-neutral, deterministic and provider-scoped, with capability/provenance separated and no volatile identity fields.

## Notes

Supersedes: RO03
Migration: capability-rebaseline-v3-2026-09
Successor key: run-rocm-vulkan-provider-ro03

External dev-gpt holistic review (2026-09-10, req_9f60aaa2ae5f4b88): FREEZE WIRE MODEL then GO. Conceptual design (RV127's HIP/Vulkan-neutral envelope) is correct; one residual mixing to fix: extensions/features/limits/device facts belong in CapabilitySnapshot, NOT in ResolvedStackIdentity — the latter is software/provider identity only. Freeze canonical component/module identity representation, canonical JSON encoding, version/domain tagging, and field-ordering rules BEFORE writing probes. One shared implementation/schema for both HIP and Vulkan. Confirmed sole authority for "expected resolved HIP/Vulkan software/provider identity" (ResolvedStackIdentity) and "device/runtime capabilities" (CapabilitySnapshot) — RRBC02 must consume these, never invent a parallel Vulkan identity digest (see RRBC02's own notes for the reciprocal resolution). Execution order: ranked #7.

CORRECTION from deeper repo-validated dev-gpt review (2026-09-10): architecture (ResolvedStackIdentity vs CapabilitySnapshot split) remains right, but "CapabilitySnapshot" collides in name with this project's EXISTING tuning CapabilityMask128/HIP producer-capability system, which describes a different thing (producer semantic-compatibility bits, not runtime device/API/provider facts). Rename this item's concept to RuntimeCapabilitySnapshot (or similarly disambiguated) before implementing, to avoid two same-named-but-different capability concepts in the codebase. Execution order shifts to #6 in the revised sequence.

PAUSED 2026-09-10 (user directive): Vulkan is out of scope for now -- plans may continue to be updated/reviewed, implementation is paused. Design above (freeze wire model, rename to RuntimeCapabilitySnapshot) stands for when resumed.

## Change Log

- 2026-09-09T10:59:48.032974+00:00 (created-by): Created by capability-rebaseline-v3
- 2026-09-09T11:16:51.254873+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:standards, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20260909_115759_created-and-populated-the-192_2958
- 2026-09-09T11:58:01.519983+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T00:07:41.712289+00:00 (updated-by): Updated: section:notes
- 2026-09-10T00:08:06.761608+00:00 (updated-by): Updated: order=7, priority='P2'
- chg_20260910_000828_reviewed-and-re-planned-all-pe_3612
- 2026-09-10T00:08:28.964266+00:00 (updated-by): Updated: section:ledger-events
- chg_20260910_001436_completed-the-planning-rebasel_5794
- 2026-09-10T00:14:43.400828+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T00:18:57.949636+00:00 (updated-by): Updated: order=6, section:notes
- 2026-09-10T00:25:55.832992+00:00 (updated-by): Updated: section:notes
- chg_20260910_002605_paused-all-vulkan-provider-imp_6846
- 2026-09-10T00:26:05.841918+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T00:27:50.126765+00:00 (updated-by): Updated: section:files, section:validation
- 2026-09-10T03:28:51.350912+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- chg_20260910_032911_repaired-three-providerrun-su_5934
- 2026-09-10T03:29:11.998186+00:00 (updated-by): Updated: section:ledger-events
- 2026-10-02T12:34:44.314152+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:effort_risk
- 2026-12-15T15:12:45.493185+00:00 (state-transition): State: pending → superseded

## Closure 2026-12-16

Superseded by owner direction: there has been no llama.cpp work since 2026-12-05, and the programme is the speed of one
Radiance engine (owner correction 2026-12-15). This item belongs to the llama.cpp, tuning-campaign or provider lane,
whose role the Radiance kernel harness, the replay ladder and Gate E now fill. It was closed without being carried out:
nothing here was measured or shipped by this closure, and no result is claimed. Reopen it as a new item if llama.cpp work
resumes.

