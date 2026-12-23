---
id: NCK04
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-20T09:25:04.004043+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: L
---

# Qualify native FP8 and BF16-key/INT8-value sparse KV at 1M

## Description

After NCK02 use BF16 as reference, qualify native FP8 first and build a separate bf16_i8 sparse MQA trial on R9700. FP8 can proceed to NCK07 independently. Compare quality at actual depth before recommending mixed precision.

## Steps

1. Verify selected store and gather kernels, core and index strides, MTP overrides and allocator bytes on TP1. Refuse unsupported combinations explicitly.
2. Extend the plugin, store, sparse gather, decode, speculative verify and prefill for rad0048 bf16_i8. Preserve the FP8 indexer and a common BF16 MTP policy for matched trials.
3. Test group scales, ragged pages, page reuse and prefix resume against an independent reference. Check pool sizing and admission.
4. Compare identical prompts at 32K, 262K and up to 1,048,576 total tokens with output space reserved. Score multi-needle retrieval at 10/50/90%, distractors, multi-hop answers, KLD, top-1 and draft acceptance. Repeat on finalists in NCK11.
5. Consider symmetric i8 only if quality or capacity results justify another kernel.

## Detailed Solution & Technical Design

See design section 7 for byte accounting. BF16 keys preserve core attention score inputs but cannot recover a token omitted by the separate FP8 indexer. Trace selected IDs and compare scores on identical selections to distinguish the two effects.

## Code Samples & Guidance

At head dimension 256 use 512 B BF16 K, 256 B INT8 V and 16 B group scales (32 values/group). Native FP8 uses 528 B per core row. Log effective types by cache group.

## Files

arch/mistrallarge5 via managed patches, libr4d-bc, rad0048 contract and admission tests, tools/tests/patch and docs/evidence/<date>-nck04-kv/.

## Validation

Patch lint, compose, libref and device tests. Compare same-build TP1 logits to BF16 with proposed mean KLD ≤0.003, p99.9 ≤0.08 and top-1 ≥97% pending owner confirmation. Report per-depth misses and exact token counts.

## Effort & Risk

Large. Sparse gathering and page strides differ from standard paged attention. Never infer activation from a config key.

## Standards

- docs/reference/patches/PATCH_AUTHORING.md: anchored `patch.py`, one anchor per hunk, explicit already-applied no-op, `SUMMARY.md` metadata matching `patch.toml`, new package `state = "untested"`.
- KV changes follow the rad0048 ABI contract; no silent fallback to bf16 when i8 is asked for.
- Card time only under the exclusive GPU lease; evidence under `docs/evidence/` with build id and activation marker.

## Acceptance Criteria

Record activation, measured bytes, admission, quality and speed for BF16, FP8 and bf16_i8. Require passing quality and no reproducible depth regression for promotion. Publish the native result early for NCK07. Document any failed arm and retain a qualified fallback.

## Notes

2026-12-20 planned from analysis only. The quality thresholds are a proposal.

2026-12-21 native FP8 compared with BF16 on the same corrected 2.11.0 IQ8R model and 7104 positions, no MTP for quality. Mean KL 0.006761, p99.9 0.12035, top-1 96.06%. All miss the proposed thresholds. Keep BF16 as reference and measure bf16_i8, including depth probes, before any promotion.

Implemented nck04-sparse-i8 as an opt-in serving chain. Packed sparse trunk uses the ABI44 writer, H256/16-head WMMA reader, separate BF16 draft core and unchanged FP8 index. Verified host unpack and libref, TP1/TP3 synthetic declare and three-rank collective schedules. Compiled the gfx1201 reader. Device KLD, retrieval, page reuse and sustained depth tests remain open.

Cold BF16 A diagnostic on 164/164/184 resident TP3 with 2048-token chunks, one 1048576 slot, seed 20261221 passed all three linked facts at offsets 104806/524032/943257 in 1048064 uncached tokens. TTFT 596.26 s, 272 generated at 46.8 tok/s, total 602.24 s. No KV streaming, preemption or expert transfers. See docs/evidence/2026-12-21-nck08-resident and local nck-profile/million164-pair-depth. Single seed and scratch build. Mixed format and matched quality outstanding.

First TP3 mixed depth probe used 7.16 GiB but repeated output until truncation at 32K. Inspection found masked four-slot groups bypassing packed value decoding on both flat and paged layouts. Patch targets four independent load sites and checks actual composed source. Keep BF16 until device rechecks pass.

The repaired partial-group reader recovered all three facts cold at 32K, 262K and 1M on diagnostic A 164/164/184. Identical 1048064-token input at 1M. R9700 KV decreased from 9.04 to 7.16 GiB, first token 596.26 to 599.39 s, decode 46.8 to 46.6 tok/s. Zero preemptions. Keep BF16 for one session pending incremental quality and actual concurrency results. See docs/evidence/2026-12-21-nck-frontier/README.md.

The managed same-layout incremental BF16/I8 comparison on nck04-masked-02 missed all three bands versus BF16, mean KL 0.005895, p99.9 0.102847 and top-1 96.59%. Retain BF16. Two 1M BF16 sessions completed on arm A with 204/204/104 experts.

Retain BF16. Native FP8 failed quality (mean KL .006761, p99.9 .120346, top-1 96.06%). Mixed saved 1.88 GiB at 1M without a measured speed gain. Corrected B 164/164/184 mixed vs BF16 gave .006474/.166199/96.016%. Reopen on a change to the numerical path. See docs/evidence/2026-12-22-nemochonk/README.md.

Limits of coverage. No million-token accuracy guarantee follows from the two completed BF16 capacity sessions or the short paired corpus. We did not establish a mixed-cache deployment that preserves the quality gate. See docs/evidence/2026-12-22-nemochonk/README.md.

Correction, 2026-12-24: the KL figures above compare two cache formats on one build. Any arithmetic change gives the same size on this model, also with a BF16 cache in both arms. They do not show that 16/8 or FP8 loses accuracy. The first 16/8 run also predates the fix of the unstable XTX prefill kernel. [NCK25](../../active/run-nemochonk-tp3/NCK25.md) reopens 16/8. See docs/evidence/2026-12-24-nck25-kv-quality.

## Change Log

- 2026-12-20T09:25:04.004043+00:00 (created-by): Created by claude
- 2026-12-20T09:25:15.487062+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-21T11:50:02.850869+00:00 (updated-by): Updated: section:title, work='L', section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-21T12:41:24.697181+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T12:41:44.233638+00:00 (updated-by): Updated: section:notes
- 2026-12-21T14:39:52.126244+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:52:35.214718+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:16:57.087470+00:00 (updated-by): Updated: section:notes
- 2026-12-21T17:47:59.018196+00:00 (updated-by): Updated: section:notes
- 2026-12-21T18:47:27.787618+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:42:09.160253+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:42:29.405998+00:00 (state-transition): State: in_progress → completed
- 2026-12-22T08:28:21.181800+00:00 (updated-by): Updated: section:notes
