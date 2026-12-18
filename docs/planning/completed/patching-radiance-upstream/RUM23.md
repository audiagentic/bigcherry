---
id: RUM23
order: 0
plan: patching-radiance-upstream
state: deferred
created-at: '2026-12-02T22:40:29.876752+00:00'
breadth: ''
skill: ''
created-by: agent
---

# Audit native Radiance KV-cache quantisation integration

## Description

Standalone review-first audit of E4M3, V4, K6V4, B16F8 and B16I8. Compare exact upstream and composed source, trace full storage and execution contracts, identify defects and optional simplifications. Preserve correct working formats. Independent of helper migration and kernel plans.

## Steps

1. Read-only inventory of current release and upstream: every advertised KV format, actual selected rows, architecture-specific capabilities and ABI changes. 2. Trace layout/codec contract through config, model admission, declaration, planning, binding, allocation and store/read; inspect fused paths, all ranks, and cache lifecycle. 3. Audit native extension seams against each patch hunk; record retain/fix/optional with file:line, invariant, evidence and risk. 4. For any proposed change provide exact functions/rows, minimal diff strategy, failing-first test, compatibility/migration implications and rollback. 5. Write a source-anchored report with supported/refused/unverified cells and recommendation; close the review independently of implementation. Raise proven defects with severity and affected releases; scope corrective work separately. Optional simplification only with owner approval and demonstrated benefit; retain working code by default.

## Detailed Solution & Technical Design

Starting evidence (2.4.1 composed af649ce6410c6db5d1aa383ebb58692b, not a fresh release qualification): abi/rad_builder.h:98–153 defines typed RadKVLayout and one RAD_KV_LAYOUTS table; native NONE delegates to rad_kv_row_elems, packed requires RAD_U8 and aligned dimensions. Fields at 419/624/1956 transport layout and capabilities. core/engine_bringup.cpp:1273–1295 admits model via packed_kv_model_supported before planning, explicitly disables kv_resident where streamed writer absent. core/mem/kv.cpp:153–190 refuses invalid group, takes page from selected attention constraints and checks declared vs computed bytes. core/runtime/kvbind.cpp:43 and libr4d/r4d_shapes.cpp:924–927 derive shape from same descriptor. This supports retaining the current architecture, not proof all paths agree. Re-establish these anchors on exact current pin. Compare unpatched upstream via diff, not stale ABI assumptions. Distinguish kernel row eligibility from runtime storage contract; public kernel API does not independently define a novel cache format. Preserve shared descriptor and minimal ABI extension unless actual equivalent native support is demonstrated.

## Code Samples & Guidance

Trace RadKVLayout from config through RadBuildCtx, RadKVGroupDecl, RadArchProbe.kv_layout_ok, builder and KVGroupPlan to kvbind and operand shape. At H256 assert descriptor-derived bytes/head: V4=400, K6V4=352, B16F8=768, B16I8=784; E4M3=512, native I8=516 (RUM07). For packed formats assert bytes_per_block=page_tokens * rank_local_kv_heads * rad_kv_group_row_elems(layout,RAD_U8,head_dim) * bound_layer_count with checked arithmetic. Test offsets, alignment, last row, padding and scales, including mismatched declarations and unknown layout/codec rejection. No duplicate dtype switches. Keep logical head_dim distinct from physical byte extent. Trace selected fused and standalone writers and every actual attention reader, including split merge, QSA and shared MTP. Preserve DFlash2 native E4M3. Compare independent codec oracle and exact stored bytes before moving kernel rows; use native RadKernelInfo constraints/opd_shape/layout hooks and rad_add_plugin only where ABI supports identical semantics. Native first-compatible provider ordering is not a performance contest.

## Files

Composed and matching upstream: docs/PLUGIN.md; abi/rad_builder.h; abi/rad_abi.h and layout fingerprint; core/config.cpp; core/engine_bringup.cpp; core/build/rad_builder.cpp; core/mem/kv.cpp; core/runtime/kvbind.cpp; core/plugin/select.cpp; core/place/ and prefix-cache/tier code; arch/qwen35_fp8/ and arch/qwen4exp_fp8/; libr4d/r4d_shapes.cpp, row registrations and attention/store sources; managed rad0048–0054 packages and tests. Re-resolve paths on the current pin.

## Validation

Start from RUM03/07/09/11 and their evidence; inspect rad0048–0054 README/patch.py and historical rad0037/38/40/41/42. Record exact pin, ABI fingerprint, plugin order and per-rank selected rows. Matrix Flash-Next H256 GQA12/6 page4, Qwen35 H256 GQA6 page16, DFlash2 H128 GQA4 page16 native E4M3, TP1/2/3 actual local heads and gfx1100/1201; include unsupported 1030 or model/geometry combinations as refused/unverified, never presumed supported. Audit prefill QK/PV/both/off independently of storage; decode, partial pages, long context, spec accept/reject, prefix hits/reuse and invalidation, migration/copy/eviction/restore/abort across supported tiers (RSC30); explicitly distinguish streamed writer from tiered resident page moves. Check cache identity includes layout/dtype/geometry/ownership where needed. Offline NDEBUG tests for size/shape/ABI mismatch, negative admission and redzones first. For changed code only, match release bundle and lease-authorised device selftest, KLD/quality and paired attention + serving performance using same checkpoint, cache format, TP map, offered load and power; reuse RUM09 evidence where unchanged. Never infer pass from compilation/replay alone; report unverified cells. No GPU required to close a source-only retain decision with limitations.

## Effort & Risk



## Standards



## Acceptance Criteria

Document each format and geometry as supported, refused or unverified. Distinguish historical replay from current proof. Retain-as-is is valid completion; optional improvements require measured benefit and owner approval. No mandatory refactor, no new cache subsystem, no RUM19/RUM16 gate.

## Notes

Owner direction 2026-12-03: separate deep code review; additional work optional if implementation is sound. Coordinate RUM21 and RSC30 without duplication.

RV9811: authorized host-only parser guard finish in existing registry_test.cpp and CMake wiring. Verify exact rejection conjunction/admission assignment and real pinned packed lookup; retain seven managed names and explicit i4r/i6r omissions. Validate native contract targets, >=5 source mutations including false-positive extractor trap, masked core/lab and docs catalog. No GPU, production, commit or push; broader audit acceptance remains pending.

RV9811 host guard finish complete and closed: native contract CTest 2/2; full masked core/lab/docs 1223 passed, 18 skipped, 435 subtests passed; 12 compiled negative mutations rejected including comment/raw-string extractor traps and final failure propagation; 2 controls passed; related patch suites 4 passed/7 skipped. CMake source path availability verified with testing on/off. No admitted values or model policy changed. Logs and handoff under artifacts/logs/manual/serving-kv-parser-guard-finish and artifacts/lab/queue-handoff/serving-kv-parser-guard.md. Ledger event chg_20261204_022959_catch-drift-between-managed-kv_8267 validated. Uncommitted/unpushed by explicit instruction; broader RUM23 audit remains pending.

RSC35 additional optional audit cell: Qwen4 H256/GQA8/page4, 10 trunk+1 MTP full-attention, QSA BF16 index and native store/read/state contracts, TP1/2 actual local heads. INT8 primary, no lower-bit gate on RUM16 A or Qwen4 initial qualification. I4R/I6R native page4 body exists but exact row registration, layout and model admission unqualified; packed K6V4/V4/B16F8/B16I8 require separate exact native instantiations and geometry/streamed-store proof. Do not loosen GQA6/12 guards globally. Reuse existing descriptor, codec and RSC30 delivered/RSC31 follow-on retention lifecycle; actual accepted/rejected draft, ragged/partial page, sparse QSA boundary, restore and prefix identity. Any proposed extension after review/owner approval and measured benefit only; do not create another cache subsystem. Reference RSC35 capacity as hypothetical until owner rank receipts.

## Change Log

- 2026-12-02T22:40:29.876752+00:00 (created-by): Created by agent
- 2026-12-02T22:41:11.685708+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T22:41:29.370982+00:00 (updated-by): Updated: section:code_samples
- 2026-12-02T22:41:49.933905+00:00 (updated-by): Updated: section:validation
- 2026-12-02T22:42:15.911682+00:00 (updated-by): Updated: section:steps, section:files

## Reviews

- RV9811
- 2026-12-04T02:25:12.368103+00:00 (updated-by): Updated: section:notes
- 2026-12-04T02:32:20.594724+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:15:44.552663+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:41:15.394031+00:00 (state-transition): State: pending → deferred
