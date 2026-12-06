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

Patch-by-patch classification: review of 2026-12-06 over the 49 composed patches (20 can move wholly or partly to extensions or be retired; 29 need an upstream hook or equivalent).
- [ ] Confirm each patch's class as it is worked: wholly extensible, partly, needs a core hook, or retire
- [ ] Kernel and registration patches by upstream churn: rad0054 FP8 prefill products, rad0046 retained MoE rows (its block-FP8 weight part is deleted), rad0049 page-4 attention, then rad0051, rad0052, rad0053 packed KV rows
- [ ] Collective family rad0017, rad0021, rad0024, rad0032, rad0033 as one all_reduce provider; rad0045 replay op as a plugin schema (keep the injection hook); rad0008, rad0012, rad0022 onto native rows and tuning
- [ ] Replace libr3 and libr2 source rewrites and renamed registry wrappers with native provider reuse and owned rows
- [ ] Retire diagnostics after checking consumers: rad0004, rad0023, rad0031, rad0042, rad0055
- [ ] For each core change that stays, write the smallest upstream hook that would remove it and propose it (KV cache method rad0082, early publish rad0083, hand-off rad0002, rank assignment rad0016, packed KV storage rad0048/rad0050 first)

## Detailed Solution & Technical Design

Use merged #2187 (ab2d54d13, 2041.17.1) as the current prefill component example: components/scheduling/{CMakeLists.txt,bc_prefill_governor.h,prefill_scheduler.inc} owns policy; rad0036 retains Scheduler-private observation and admission hooks and engine.toml build-input identity. It is a core-linked component, not a public scheduler plugin; do not duplicate Scheduler or call private symbols through dlsym. For each next family audit actual upstream hook, current native/owned consumers and residual patch anchors; prefer public native APIs for kernels and typed config, component-local policy/recording with smallest managed core seam otherwise. Reuse existing scheduling, kv-cache and recorder component owners rather than copying their implementations for Qwen4. RSC35 owns temporary importer alias/tokenizer and GQA8 page4 bridge; RCS27/RCS29 own row qualification/provider replacement; RUM23 owns optional KV layout audit. Cross-reference RSC31 for residual host KV lifecycle work (RSC30 completed), VTP60 for prefill/tuning. Keep independent C acceptance, no new prerequisite to A. Preserve behavior/refusal, ABI fingerprint, build-input/cache invalidation, card-free tests, actual affected GPU parity and rollback; record removed stock and union anchors/created bytes rather than patch count.

## Code Samples & Guidance



## Files



## Validation

Unit harness per moved kernel (resources, output hashes, replay of changed rows), composition of the patch sets, and the existing footprint report for the measures.

## Effort & Risk



## Standards



## Acceptance Criteria

- No upstream kernel or registry patch retained only to register or select a BigCherry kernel.
- First-stage exposure: 530 upstream anchors on 72 files in the standard composition, 579 on 73 across compositions, subject to eligibility.
- Provider source rewrites removed wherever public extensions give the same function.
- Every remaining core patch has an upstream hook proposal or a recorded reason.
- Correctness and speed requirements still met, with no new framework or release gate.

## Notes

2026-12-06 code audit: libr3/native-shelved (1,983 lines) is not built. The IQR embed, vocabulary logits and IQR GEMM files (about 510 lines) are taken over by bc-iqr and can be deleted (update bc-iqr/origins.toml); the others were shelved for stated reasons (wrong in serving, slower, unqualified) and are to be classified before any deletion. Unchecked small items: libr2's R2_EXPERIMENTAL_I8 cannot be switched off, R2_I8_TILE_REUSE_B is set by nothing, libr3's R3_NATIVE=OFF mode may have no consumer.

Work list: docs/evidence/2026-12-06-radiance-extension-review, tables A1 (20 patches that can move or retire, with anchors removed) and A2 (29 patches needing a hook, with the missing facility), A4 (provider rewrites). rad0046: the block-FP8 weight rows go; had_quant_act_fp8 is still needed and moves to a shared provider. rad0036 and rad0083 are used by current serving configurations and are not dead.

2026-12-06 code audit: libr3/native-shelved (1,983 lines) is not built. It is kept on purpose: bc-iqr's origins.toml names the absorbed rewrites there and test_bc_iqr_kernel_order requires them, so do not delete without changing that rule. Unchecked small items: libr2's R2_EXPERIMENTAL_I8 cannot be switched off, R2_I8_TILE_REUSE_B is set by nothing, libr3's R3_NATIVE=OFF mode may have no consumer.

Work list: docs/evidence/2026-12-06-radiance-extension-review, tables A1 (20 patches that can move or retire, with anchors removed) and A2 (29 patches needing a hook, with the missing facility), A4 (provider rewrites). rad0046: the block-FP8 weight rows go; had_quant_act_fp8 is still needed and moves to a shared provider. rad0036 and rad0083 are used by current serving configurations and are not dead.

2026-12-06 migration design (same folder, migration-design.md): library order in --kernels is absolute, so a moved row needs its library listed in every serving config that needs it; libbcgfx12 is listed by none. Where upstream does not export a launch specialisation (rad0054, rad0049, rad0046's rotated quantiser), a move needs an owned launch unit or an upstream hook; do not copy kernel bodies just to drop a patch.

Order for the first moves: (1) serving configs list owned libraries where their rows must win, derived rather than hand-kept; (2) had_quant_act_fp8 rows as the first proof; (3) rad0054 kernel rows; (4) rad0049 page-4 rows.

## Change Log

- 2026-12-02T10:54:10.419965+00:00 (created-by): Created by agent
- 2026-12-02T10:54:29.019780+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-04T12:15:20.574139+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-05T23:39:46.514690+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-12-05T23:43:47.262362+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:51:09.656509+00:00 (updated-by): Updated: section:notes
- 2026-12-06T00:45:55.333675+00:00 (updated-by): Updated: section:notes
