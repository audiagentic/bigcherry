---
id: THA15
order: 0
plan: tuning-hip-autotune
state: deprecated
created-at: '2026-09-09T10:49:57.014698+00:00'
breadth: ''
skill: advanced
created-by: capability-rebaseline-v3
work: L
priority: P0
---

# HI171 — Provenance-safe promoted-winner execution and winner-vs-runner-up counterfactual replay audit

## Description

Perform provenance-safe promoted-winner execution and winner-versus-runner-up counterfactual replay using immutable source ranking decisions and exact runtime/build identity.

## Steps

1. Persist immutable source top-2 ordering, candidate/config/artifact hashes, selection_id, and source-decision digest at promotion time.
2. Resolve replay manifests strictly from immutable provenance; legacy/incomplete decisions are UNREPLAYABLE_PROVENANCE and require fresh tuning.
3. Generate winner and runner-up manifests differing only in candidate binding under invariant workload, build, runtime, environment, and hardware.
4. Run correctness, activation, and exact-launch gates before timing.
5. Collect multi-session interleaved winner/runner-up/native evidence with cache refresh and teardown receipts.
6. Verify MTP behavioral equivalence and report predicted-versus-measured E2E effect; never rerank from current policy or mutable caches.

Conditional candidate scopes consolidated from THA24 and THA25 (2026-11-20); these are not qualified or selected production winners:
- THA24 custom gfx1100 Q8_0×Q8_1 WMMA shape K=5120, M=6144, N=512: keep custom_kernel opt-in; require architecture mask and stable identity, distinct correctness reference, SHA-256 architecture-matched resource report, passed benchmark evidence and offline regression tests before any runtime/catalog inclusion. Preserve native candidates/default.
- THA25 gfx1100 Q8_1 activation reuse/K-tile/fused gate+up prefill: instrument Q8_1 launch/source identity/grouping and weighted node timing; prove prepacked native entry and execution-scoped planner compatibility/lifetime; clone exact shapes; measure occupancy/I/thread/tile/LDS independently; consider fused prefill only after separate stability proof. Require production replay and complete evidence contract.
Both candidates must satisfy THA15’s immutable source ranking, exact build/shape/signature identity, correctness/activation/final-launch and candidate-only winner-vs-runner-up comparison requirements.

## Detailed Solution & Technical Design

Capability owner: tuning

Split assessment: One independent boundary; Build/Run support is a dependency.

Overlap assessment: No duplicate boundary found; related items are prerequisites or adjacent evidence.

## Code Samples & Guidance



## Files

production ranker/promotion metadata; replay manifest resolver; counterfactual runner; provenance and MTP equivalence evidence

## Validation

Immutable provenance hash checks; strict missing/mismatch rejection; winner/runner-up manifest diff audit; activation and final-launch evidence; multi-session performance matrix; MTP acceptance/output equivalence; cache refresh and clean shutdown.

THA24: run HI25 readiness/full suite; verify architecture mask, stable identity, independent reference, resource report digest and benchmark evidence. THA25: verify Q8_1 counter/identity telemetry, graph lifetime and workspace, correctness, multi-GPU behavior, causal kernel/E2E evidence and complete production replay provenance. For both, audit winner/runner-up manifests differ only in candidate binding, verify final launch and graceful teardown, and reject incomplete provenance. No benchmark was run for this planning transfer.

## Effort & Risk



## Standards

Capability rebaseline v3 REVIEW_PROTOCOL.md; preserve historical provenance.

## Acceptance Criteria

Every admitted comparison is provenance-bound, candidate-only divergent, activation-verified, correctness-equivalent, and backed by repeatable counterfactual timing. Incomplete historical decisions are rejected rather than reconstructed.

Neither custom gfx1100 candidate reaches runtime/catalog or production replay without complete architecture/build/shape/signature identity, independent correctness, activation/final launch, resource and benchmark evidence. THA25 additionally proves graph/workspace lifetime, Q8_1 launch identity/grouping, independent tile/resource experiments and causal E2E contribution. Preserve native as default; candidate comparisons are provenance-bound, candidate-only divergent and runner-up auditable. No qualification or promotion is claimed here.

**Transferred THA08 acceptance (independent gate):** Preserve the HI141 w4:nw8:rpb1:sk0 candidate failure investigation. Under THA15's immutable winner-vs-runner-up/forced-native replay, map Qwen3.8-27B target ctx_tgt versus separate draft ctx_dft, the NextN target-hidden-state handoff, and physical dispatch of ne1=[5120,4,1,1] (which context and route emitted the same signature). Compare full-logit/target-greedy and fixed-draft MTP acceptance against native reference, distinguishing global signature-keyed cache reuse from actual shared compute. Produce an evidence-backed shared-versus-independent fault classification and update the HI141/HI143 behavioral corpus/gate before any winner promotion. Equality of signatures alone is not proof of a shared trunk or of the observed acceptance collapse.

## Notes

Supersedes: HI171
Migration: capability-rebaseline-v3-2026-09
Successor key: tuning-hip-autotune-hi171

Supersedes: HI171
Inherited semantic scope: preserve immutable top-2 ordering, selection digest, strict UNREPLAYABLE_PROVENANCE behavior, invariant counterfactual manifests, and MTP equivalence gates.
Migration: capability-rebaseline-v3-2026-09

Conditional custom candidate qualification gates consolidated from THA24/THA25 on 2026-11-20 after RV4250. Both sources are preserved as superseded records; the candidates remain opt-in/unqualified pending all offline and real-device evidence. This update does not authorize implementation or production use.

CONSOLIDATION 2026-11-22 HIP-AUTOTUNE: receiving THA08. Existing scope and acceptance are retained. The original historical source plans and evidence are archived as superseded, not completed. No new kernel, orchestrator, scheduler, patch, GPU result, runtime activation or performance qualification is implied. Changes use the existing owning implementation only.

## Change Log

- 2026-09-09T10:49:57.014698+00:00 (created-by): Created by capability-rebaseline-v3
- 2026-09-09T11:06:08.560483+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:standards, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20260909_115759_created-and-populated-the-192_2958
- 2026-09-09T11:58:00.918682+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-09T12:09:23.246039+00:00 (updated-by): Updated: section:title
- chg_20260910_001436_completed-the-planning-rebasel_5794
- 2026-09-10T00:14:42.484034+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T02:24:15.859276+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:acceptance_criteria, section:notes
- chg_20260910_022438_the-next-five-high-risk-tuning_6580
- 2026-09-10T02:24:38.740975+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4250
- 2026-11-20T03:15:04.278887+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes
- RV4500
- 2026-11-22T10:18:16.927470+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-18T08:39:21.936816+00:00 (state-transition): State: pending → deprecated
