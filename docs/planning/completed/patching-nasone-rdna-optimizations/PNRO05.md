---
id: PNRO05
order: 0
plan: patching-nasone-rdna-optimizations
state: deprecated
created-at: '2026-09-09T10:52:33.316789+00:00'
breadth: ''
skill: advanced
created-by: capability-rebaseline-v3
work: L
priority: P0
---

# Chunk GDN MTP prefill prefix while preserving snapshot tail

## Description

TODO, NOT-READY (rescoped). Verified via patch.py: 1254 only defines the eligibility predicate `bigcherry_nro05_mtp_prefix_candidate()` -- prefix execution, temporary state ownership, the K-token sequential tail, snapshot publication, and fallback are all unwired (nothing actually runs the prefix/tail split). Qualify the MTP-specific GDN prefix/tail composition independently from PNRO04's raw kernel once wired.

## Steps

1. Require PNRO04 and enable only non-KDA, K>1, n_seqs==1, sufficiently long supported sequences (existing predicate).
2. Extend ggml_cuda_op_gated_delta_net_impl() (verify exact function name/location at implementation time) to actually run [0, n_tokens-K) through PNRO04's chunked kernel into pool-owned temporary state, then exactly K tokens through the existing stock sequential recurrence -- this wiring does not exist today.
3. Publish output/snapshot slots ONLY after both stages succeed; preserve original state/output until success so a rejection can safely rerun the full sequential path.
4. Add a prefix-tail activation marker (BIGCHERRY_PATCH_TRACE-gated) -- none exists today.
5. On synchronous rejection/failure, use original full-sequential path.
6. Validate every snapshot slot, final recurrent state, output/logits, threshold edges, K=2/3/5/8, sequence count, graph capture/replay, and pool lifetime.
7. Include FP32 chunked-prefix control where feasible to separate orchestration errors from BF16 kernel error.
8. Measure prefix savings versus transition/allocation overhead and MTP acceptance.

## Detailed Solution & Technical Design

Capability owner: patching

Split assessment: One independent boundary; Build/Run support is a dependency.

Overlap assessment: No duplicate boundary found; related items are prerequisites or adjacent evidence.

## Code Samples & Guidance



## Files

patches/1254_nro05_gdn_mtp_prefix_tail; orchestration/snapshot path; snapshot fixtures; MTP evidence

## Validation

Patch mechanics: `PYTHONPATH=tools python -m bigcherry patch-lint patches/1254_nro05_gdn_mtp_prefix_tail`; `PYTHONPATH=tools python -m bigcherry patch-rebase-check --focal-overlay 1254_nro05_gdn_mtp_prefix_tail --source bigcherry-tuning --requires 1253_nro04_gfx1100_bf16_chunked_gdn`; package pytest offline. Per-slot/final-state parity, nonqualifying-shape fallback, threshold+/-1, K=2/3/5/8, single/multi-sequence, launch rejection, pool reuse, graph replay fixtures; FP32 chunked-prefix control to separate orchestration vs kernel error. Hardware (dev, gfx1100): `python -m bigcherry.patch.validation_campaign --overlay 1254_nro05_gdn_mtp_prefix_tail --requires 1253_nro04_gfx1100_bf16_chunked_gdn --arch gfx1100` measuring prefix savings vs transition/allocation overhead and MTP acceptance.

## Effort & Risk



## Standards

Snapshot/state restoration correctness; preserve sequential fallback; preregister tolerances inherited from PNRO04.

## Acceptance Criteria

Every snapshot and final state matches registered tolerance; all nonqualifying shapes retain sequential path; MTP acceptance is not regressed; positive E2E effect is statistically supported.

## Notes

Supersedes: NRO05
Migration: capability-rebaseline-v3-2026-09
Successor key: patching-nasone-rdna-optimizations-nro05

Supersedes: NRO05
Inherited semantic scope: preserve prefix/tail boundary, snapshot ordering, failure fallback, state lifetime, and acceptance-aware qualification.
Migration: capability-rebaseline-v3-2026-09

2026-09-24 relevance at b11126: IMPLEMENTED-AS-PATCH. patches/1254_nro05_gdn_mtp_prefix_tail exists, state=untested, depends on PNRO04's patch 1253. No upstream equivalent. Disposition: validate/qualify existing patch; no GPT design needed.

2026-09-24 GPT review req_215c89d0b13a4bb7 applied: verified 1254 only defines the eligibility predicate with no prefix execution, temp state, tail, publication, or fallback wired -- added the required extension to ggml_cuda_op_gated_delta_net_impl(), the success-gated publication order, and a required activation marker (none existed).

2026-09-25 (d423644d): 1254 ports block 02's MTP prefix path on top of 1253: for K>1, single sequence, n_tokens > K+64, BF16 chunked GDN on the first n_tokens-K tokens then sequential on the last K (snapshot slots exact); RDNA3/RDNA4 S_v==128 only (fork's fp32 fallback not ported). Marker patch=1254_nro05 path=gdn_mtp_prefix_bf16. Contract NRO05-GDN-MTP-PREFIX added (mtp_verify on qwen35b MoE+MTP). Producer still to write (needs the MTP server lane).

2026-09-26: hardware finding -- backend_reference (full-vocab logprobs on an MTP llama-server) cannot work: with draft-mtp the server returns completion_probabilities only for tokens the main sampler produced, not for accepted draft tokens (gfx1201 s1: 2 rows for 32 tokens). Earlier crashes (multi-row and row-less events) were parser issues, fixed in 39beb84e/ec62fcdf. Remaining 1254 serial-2 sessions disabled. Correctness method must be redesigned: e.g. temperature-0 generated-token identity under MTP (content/tokens stream) plus full-vocab comparison with MTP off on the prefix-tail workload, or a direct GDN op-level backend reference (test-backend-ops) for the prefix/tail shapes. Needs a design decision before rerun.

2026-09-26: correctness redesigned (owner-approved recommendation). backend_reference now requires BOTH (1) test-backend-ops GATED_DELTA_NET on both arms within the CPU-reference tolerance, with 1254 adding S_v 128 / K>1 / n>K+64 prefix-tail cases (n=100,200 K=5; n=130 K=2; boundary n=70/69 K=5) and the same 5e-2 bf16 gate 1253 uses, control = baseline + 1253; and (2) greedy temperature-0 MTP (draft-n-max 4) generation of 64 tokens with identical token ids on both arms. Activation requires the marker in the subject's test-backend-ops output and server log. Serial-2 1254 jobs to be re-enabled on the new producer.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE into llama-only QFP17 GDN lane, not core" was NOT applied; this item stays open. Why: engines/llamacpp/patches/1254_nro05_gdn_mtp_prefix_tail/patch.py:30 contains actual BF16 prefix plus sequential tail and patch.toml:4 remains untested; the old predicate-only summary is stale. docs/planning/active/patching-nasone-rdna-optimizations/PNRO05.md:16-65 demands exact per-K snapshot/rollback/failure and MTP acceptance qualification, while docs/planning/active/patching-qwen-flash-next/QFP17.md:75-89 addresses general prefill GDN and does not expressly own these MTP-tail invariants. Active items that reference this one: BCOP113, BCOP225, PRBE18. Keep the independent 1254 MTP snapshot and rollback qualification until QFP17 explicitly accepts all slots, fallback and failure-atomic publication.

2026-11-29: back to pending, not being worked on and not complete. The patch is untested. Remaining before any activation: composition on the current pin, snapshot/rollback/fallback, full-row numerical and graph capture validation against the changed upstream snapshot guarantees.

Deprecated 2026-12-06 (owner direction 2026-12-05: Radiance only, no llama.cpp work). This item's work target is the llama.cpp engine, its patch tree or its measurement recipes; a read-only audit found nothing under engines/radiance that references it. Nothing was deleted: the patch tree, recipes and evidence are unchanged. To revive: set the state back to pending (the planning tool moves it back to active/) and re-check its steps against the current llama.cpp pin.

## 2026-10-15 upstream snapshot/ownership fence (BCOP225)

1253 is validated **only for its K=1 BF16 GDN path** on older b11126 receipts; 1254 remains independently untested and must not inherit its status. Merged llama.cpp [#29353](https://github.com/ggml-org/llama.cpp/pull/29353) adds an MMA GDN path and changes the general GGML contract so that when n_tokens>K only snapshot slot 0 is guaranteed. That does **not** establish 1254's stronger exact K-slot prefix/tail rollback semantics. On future b11552+ rebase/port, compare K=2/4/7 every snapshot, final F32 recurrent state, accepted-draft rollback and graph replay before permitting upstream dispatch. The 1253 BF16 KKT switch admits GQA ratios only {1,2,3,4,6,8}; 1254 must preserve a pre-launch ratio guard or sequential fallback if it reuses that kernel. No new MTP qualification or patch was run here.

## Change Log

- 2026-09-09T10:52:33.316789+00:00 (created-by): Created by capability-rebaseline-v3
- 2026-09-09T11:08:52.793774+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:standards, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20260909_115759_created-and-populated-the-192_2958
- 2026-09-09T11:58:01.071633+00:00 (updated-by): Updated: section:ledger-events
- chg_20260910_001436_completed-the-planning-rebasel_5794
- 2026-09-10T00:14:42.713426+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-10T02:26:22.478825+00:00 (updated-by): Updated: section:description, section:steps, section:files, section:validation, section:standards, section:acceptance_criteria, section:notes
- chg_20260910_022800_five-nasone-successor-plans-no_4030
- 2026-09-10T02:28:00.303796+00:00 (updated-by): Updated: section:ledger-events
- 2026-09-24T02:26:15.579509+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-09-24T04:49:16.618864+00:00 (updated-by): Updated: section:description, section:steps, section:notes
- 2026-09-25T04:23:42.505423+00:00 (updated-by): Updated: section:notes
- 2026-09-25T04:23:45.397057+00:00 (state-transition): State: pending → in_progress
- 2026-09-25T14:14:50.103255+00:00 (updated-by): Updated: section:notes
- 2026-09-25T19:42:52.791498+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:24:44.688947+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:41:47.858677+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:42:26.866875+00:00 (state-transition): State: in_progress → pending
- 2026-12-06T05:25:22.848707+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:31:12.374409+00:00 (state-transition): State: pending → deprecated
