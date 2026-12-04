---
id: RUM21
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T10:54:10.419965+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# RUM16 Delivery C: rank, tuning, collective, prefill, KV and diagnostic patch contraction

## Description

Split out of RUM16 (owner direction 2026-12-02). Delivery C of the native-first consolidation: rank, tuning, collective, prefill, KV and diagnostic patch contraction per the existing audit and RSC26/RSC28/RSC30 follow-ons, plus optional shared transfer admission only on measured contention. Independent of RUM19; existing releases and RSC30 work continue and are not helper prerequisites.

## Steps

Contract one patch family at a time against its native successor: record the native successor or the remaining delta, prove parity with the unit harness, archive the retired patch unchanged, and release. No change of defaults or capabilities without owner approval.

## Detailed Solution & Technical Design

Use merged #2187 (ab2d54d13, 2041.17.1) as the current prefill component example: components/scheduling/{CMakeLists.txt,bc_prefill_governor.h,prefill_scheduler.inc} owns policy; rad0036 retains Scheduler-private observation and admission hooks and engine.toml build-input identity. It is a core-linked component, not a public scheduler plugin; do not duplicate Scheduler or call private symbols through dlsym. For each next family audit actual upstream hook, current native/owned consumers and residual patch anchors; prefer public native APIs for kernels and typed config, component-local policy/recording with smallest managed core seam otherwise. Reuse existing scheduling, kv-cache and recorder component owners rather than copying their implementations for Qwen4. RSC35 owns temporary importer alias/tokenizer and GQA8 page4 bridge; RCS27/RCS29 own row qualification/provider replacement; RUM23 owns optional KV layout audit. Cross-reference RSC31 for residual host KV lifecycle work (RSC30 completed), VTP60 for prefill/tuning. Keep independent C acceptance, no new prerequisite to A. Preserve behavior/refusal, ABI fingerprint, build-input/cache invalidation, card-free tests, actual affected GPU parity and rollback; record removed stock and union anchors/created bytes rather than patch count.

## Code Samples & Guidance



## Files



## Validation

Per reduction: exact parity evidence, deletion register, rollback, and a measured lower maintained footprint (patch and source line counts).

## Effort & Risk



## Standards



## Acceptance Criteria

Each patch family in the audit is contracted to its native successor or explicitly retained with a stated reason, with archives intact and no regression.

## Notes



## Change Log

- 2026-12-02T10:54:10.419965+00:00 (created-by): Created by agent
- 2026-12-02T10:54:29.019780+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-04T12:15:20.574139+00:00 (updated-by): Updated: section:detailed_solution
