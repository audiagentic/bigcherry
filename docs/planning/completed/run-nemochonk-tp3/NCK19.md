---
id: NCK19
order: 0
plan: run-nemochonk-tp3
state: superseded
created-at: '2026-12-21T19:10:12.298116+00:00'
breadth: ''
skill: advanced
created-by: codex
priority: P1
work: L
---

# Profile and optimize Nano sparse indexer, top-2048 selection and shared KV on R9700

## Description

**Merged into [NCK23](../../active/run-nemochonk-tp3/NCK23.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Measure the existing four-head score and Nano selection rows before porting another radix algorithm. Isolate context-dependent cost without repeatedly filling a million-token model.

## Steps

1. Build deterministic scored-row fixtures at 2047, 2048, 2049, 32K, 128K, 262K and 1M. Add ties across the cutoff, signed zero, padding, causal limits, slot remapping and partial groups. Check ordered logical IDs and physical slots against an independent CPU oracle using the specified tie rule.
2. On leased gfx1201 replay the current dsa_token_score_fp8_h4 and dsa_token_select_nemo_i32 providers, recording the issued kernels, scratch size, fallback and row count. Compare score, select and attention time separately. Use one or a few queries per long row before scaling prefill.
3. Only for measured bottlenecks, compare multi-block versus single-block selection and an 11/11/10-bit radix candidate. Independently test fused projections, KV sharing across query heads and split-KV prefill. Include permutation, split reduction, synchronization and extra scratch costs.
4. Confirm the winner with actual scores and a paged BF16 attention slice, then run cold retrieval, teacher-forced quality and matched load. Keep mixed-cache evaluation separate under NCK04.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Pinned libr4d/r4d_ernie_dsa.hip, libr4d/r4d_rows.cpp and arch/mistrallarge5/rad_block_sdsa.h via experimental patches. tools/tests/patch/fixtures/nck04_sparse.cpp and tools/lab/radiance/nck04_depth.py.

## Validation

Verify exact selection on fixed scores, compare attention outputs against a reference and report p50/p95 device time and peak scratch. Test one and four sequences and positions around page boundaries. Synthetic 1M score rows cannot qualify a 1M session.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish the relative cost of scoring, selection and attention at actual depth. Require preserved causality and tie handling, NCK07 quality, and a net TTFT or decode improvement with no loss of usable KV capacity.

## Notes

Deferred for this profile. Reopen if a long-context profile identifies scoring or selection as the dominant cost. Preserve BF16 and check exact slots before changing the selector. See docs/evidence/2026-12-22-nemochonk/README.md.

Include grouped expert prefill from NCK15 only if profiling shows that a whole expert block dominates the long-prompt critical path. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T19:10:12.298116+00:00 (created-by): Created by codex
- 2026-12-22T07:19:00.491426+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:27:28.887219+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:48.875590+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.544756+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:19.899716+00:00 (state-transition): State: pending → superseded
