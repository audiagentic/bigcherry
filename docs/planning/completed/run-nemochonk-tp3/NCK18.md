---
id: NCK18
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T19:09:18.153687+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Screen adaptive MTP, partial drafts and suffix proposals for Nano

## Description

Estimate the gain per verified token before changing the execution engine. Use the model’s serial MTP head and retain the undrafted target as the correctness reference.

## Steps

1. Verify actual model shapes, draft cache semantics and supported depths. Start with the current trial controls 0 and 3. Collect per-step proposed and accepted token IDs, verification time, rollback and rejection positions for code, chat, repetitive and low-acceptance prompts.
2. Offline, replay prefix-only suffix lookup and earlier stop decisions. Estimate committed tokens per total draft, transfer, verification and recovery time. Include misses and rejected work. Do not infer unknown proposals at unmeasured depths.
3. In a private one-layer fixture compare full versus hot-expert or cheaper output-head proposals. Measure 6900 XT draft compute and transfer against local draft cost, with separate expert-helper contention trials. Replace the old benchmark’s fixed model geometry with Nano metadata and include sparse attention and shortcut MoE.
4. For survivors test dynamic fallback and supported depths with the real verifier. Include forced rejection at each position, checkpoint rollback, EOS, cancellation, rank agreement and prefix resume. Require target verification of every proposal.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/radiance/rdna2-draft-bench.hip, nck07_trial.py and nck11_load.py. Pinned mistrallarge5/rad_block_ml5_mtp.h and draft scheduling via the existing experimental patch chain.

## Validation

Use held-out token streams and same-build undrafted controls. Report accepted length distribution, target passes per committed token, wall throughput, p95 gaps, added VRAM and lost capacity at one and four streams. Compare greedy target IDs and separately validate any sampling mode.

## Effort & Risk



## Standards



## Acceptance Criteria

Show a measured net gain after verifier, rollback and transfer costs with no unexplained target changes. Fall back on low acceptance. Keep unsupported depths and unverified partial proposals experimental.

## Notes

Use coupled block verification at depth 3 with 164/164/184. Undrafted vs drafted at temperature zero, 122.33 vs 183.63 solo and 320.58 vs 355.94 aggregate tok/s. No expert moves. One near tie at token 54 on the greedy control. Leave adaptive depth and suffix proposals experimental. See docs/evidence/2026-12-22-nemochonk/README.md.

Accept MTP 3 with block verification and coupling. On 2.12, hybrid on versus off at T0 reached 183.81 vs 180.13 solo, 344.33 vs 343.24 at four and 278.45 vs 281.36 at eight. Use the default hybrid lookup for the four-slot profile. At low acceptance compare the undrafted control. The 34K T0 length failures, first differences and whole-record diagnostic are recorded. No unverified proposals or extra adaptive policies are enabled. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:09:18.153687+00:00 (created-by): Created by codex
- 2026-12-22T04:45:50.245245+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:07:20.055893+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:07:28.071329+00:00 (state-transition): State: pending → completed
