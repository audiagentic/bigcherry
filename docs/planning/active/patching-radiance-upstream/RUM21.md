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

- [ ] Classify every live patch as plugin, partial plugin/core seam, required core hook or proved deletion. The A1/A2 tables are a work list, not completed retirements; record actual composed anchors and consumers.
- [ ] With RUM32, retire rad0046 only after all remaining row/rotation/alignment dependencies are removed or separately retained, and -bc Hadamard quantisers are selected and byte-equal on gfx1201/1100/1030; then move rad0054, rad0049 and rad0051/52/53 by qualified kernel family, keeping required mode/layout contracts.
- [ ] One all_reduce provider for rad0017/21/24/32/33; separate rad0045 replay schema from its lifecycle hook; migrate rad0008/0012/0022 to native selection/tune where equivalent.
- [x] Retire old libr3 component and live comparisons (RCS29 S14, #2490/#2500).
- [ ] RUM32 D2/D3: retire libr2 and its two rewrites; contract the seven remaining libr3d-bc rewrites and copied units. Use native libr2d/libr3d plus qualified owned rows; track actual anchor/coupling/compile savings here.
- [ ] Retire optional rad0004/23/31/42/55 only with no missing trace/test consumer, and keep needed diagnostics in the correct composition.
- [ ] Write smallest generic upstream proposals for retained core changes, especially KV tier mechanism/policy (RUM35), early publication, routed handoff, heterogeneous ranks and packed storage. One ABI change at a time.

## Detailed Solution & Technical Design

Use merged #2187 (ab2d54d13, 2041.17.1) as the current prefill component example: components/scheduling/{CMakeLists.txt,bc_prefill_governor.h,prefill_scheduler.inc} owns policy; rad0036 retains Scheduler-private observation and admission hooks and engine.toml build-input identity. It is a core-linked component, not a public scheduler plugin; do not duplicate Scheduler or call private symbols through dlsym. For each next family audit actual upstream hook, current native/owned consumers and residual patch anchors; prefer public native APIs for kernels and typed config, component-local policy/recording with smallest managed core seam otherwise. Reuse existing scheduling, kv-cache and recorder component owners rather than copying their implementations for Qwen4. RSC35 owns temporary importer alias/tokenizer and GQA8 page4 bridge; RCS27/RCS29 own row qualification/provider replacement; RUM23 owns optional KV layout audit. Cross-reference RSC31 for residual host KV lifecycle work (RSC30 completed), VTP60 for prefill/tuning. Keep independent C acceptance, no new prerequisite to A. Preserve behavior/refusal, ABI fingerprint, build-input/cache invalidation, card-free tests, actual affected GPU parity and rollback; record removed stock and union anchors/created bytes rather than patch count.

## Code Samples & Guidance



## Files



## Validation

Unit harness per moved kernel (resources, output hashes, replay of changed rows), composition of the patch sets, and the existing footprint report for the measures.

## Effort & Risk



## Standards



## Acceptance Criteria

Actual recomposed upstream exposure at most 530 anchors/72 files standard and 579/73 union if parity proves eligible; record exceptions rather than infer a saving. No upstream kernel or registry patch kept solely for a BigCherry row; 9 current native .rw (2 libr2 + 7 libr3d-bc; historical baseline 19), plus 2 rewrites.txt files (11 files / 1,028 physical lines total), -> 0 without speed loss. Every remaining core change has a named upstream facility or justified retention. Row, layout, numerical-mode, collective, memory and replay proofs use same-pin A/B, selected and issued rows, with no added framework or release gate.

## Notes

2026-12-11 reconciliation (Radiance 2.9.0): older native-shelved and 19-rewrite counts below are historical. Current component trees contain 2 libr2 and 7 libr3d-bc .rw files. RUM32 now owns ordered D2/D3 execution, including generic and private helper dependency removal and row-level acceptance. Count actual remaining rewrite blocks, patch anchors and copied units each slice; do not credit a rename as contraction. rad0046 retirement remains separate, requiring all residual weight/rotation/alignment and activation consumers to qualify.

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
- 2026-12-06T13:23:40.829554+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
