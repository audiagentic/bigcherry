---
id: RNX06
order: 6
plan: patching-r9700-cross-rdna
state: deprecated
created-at: '2026-10-03T01:33:14.272453+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# R9X06 — Routed-expert residency cache and pinned-host backing

## Description

Evaluate a llama.cpp-native VRAM hot-expert cache backed by pinned system memory as a conceptual transplant of the r9700 LRU design, preserving ggml tensor ownership, quant layout, split semantics, and allocator lifetime.

## Steps

- Trace Qwen4Exp expert weights through graph construction, loading, buffer placement, MUL_MAT_ID/MMQ dispatch, and meta/tensor-split ownership.
- Use 1279 routing dumps to simulate static placement and LRU hit-rate/capacity curves before implementation.
- Define per-layer/per-rank resident slots, deterministic replacement, no eviction during dispatch, explicit capacity/disable control, stream dependencies, native quant representation, and hit/miss/bytes/eviction counters.
- Compare static-frequency placement before accepting dynamic LRU complexity; test pinned host versus staged DMA on poor mapped-host systems.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

- r9700_vllm/moe/cache.py
- kernels/third_party/davetha/r4d_lru.hip
- tuning/lru_gather_bench.py
- src/models/qwen4exp.cpp
- ggml/src/ggml-cuda/mmq.cuh

## Validation

Forced hit/miss/eviction, all-zero/one-hot/Zipf/uniform routes, context reset, MTP, tensor split, exact logits/tokens, PCIe bytes/token, E2E, allocator/lifetime integrity, and realistic VRAM-budget comparisons.

## Effort & Risk



## Standards

No unsafe GGUF mutation or cross-rank implicit sharing; preserve Apache-2.0 provenance for davetha code if adapted.

## Acceptance Criteria

- Reject early if realistic capacity cannot reduce host traffic.
- Promotion requires a documented VRAM-budget E2E win and no lifetime corruption.
- Prefer static top-N placement when it matches LRU results.

## Notes

Original source alias is R9X06. Status remains feasibility-gated. Related owners 1235, 1280, 1286, 1292. Review ownership overlap with MET01–MET06 before reconciling.

Verbatim legacy source retained during R9X→RNX migration:

# R9X06 — Routed-expert residency cache and pinned-host backing

Status: planned / feasibility-gated
Proposed patch: `1307_r9x_moe_expert_cache`
Depends on: R9X01; routing census from 1279
External source: `r9700_vllm/moe/cache.py`, `kernels/third_party/davetha/r4d_lru.hip`, `tuning/lru_gather_bench.py`
Related BigCherry memory work: 1235, 1280, 1286, 1292



GPT design pass (req_83e7cdc000be4b9e): keep blocked pending MET ownership resolution. RNX06 and QFN02 both consume the 1279 routing evidence and propose placement changes; resolve ownership and the authoritative placement contract before coding.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE into MET07 for llama-only; do not build parallel Radiance cache" was NOT applied; this item stays open. Why: docs/planning/active/patching-r9700-cross-rdna/RNX06.md:16-25,38-50 requires pinned-host backing and per-rank/split expert residency with hit/miss/traffic and lifetime validation. docs/planning/active/patching-moe-expert-tiering/MET07.md:14-27,54-60 is active but explicitly single-card and refuses tensor split; merging all of RNX06 there loses mixed-card and pinned-host feasibility criteria. Active items that reference this one: RNX09. Keep the multi-device/pinned-host feasibility decision distinct; share single-card hot-cache tests with MET07 without discarding split-mode gates.

Deprecated 2026-12-06 (owner direction 2026-12-05: Radiance only, no llama.cpp work). This item's work target is the llama.cpp engine, its patch tree or its measurement recipes; a read-only audit found nothing under engines/radiance that references it. Nothing was deleted: the patch tree, recipes and evidence are unchanged. To revive: set the state back to pending (the planning tool moves it back to active/) and re-check its steps against the current llama.cpp pin.

## Goal

Evaluate a llama.cpp-native VRAM hot-expert cache backed by pinned system memory, using r9700-stack's LRU residency design as a reference. This is a conceptual transplant, not a direct kernel port: vLLM owns weights/routing differently from ggml and BigCherry must preserve tensor ownership, quant layout, split-mode semantics and allocator lifetime.

## Source behavior to preserve conceptually

The r9700 cache keeps every routed expert in pinned host memory (UVA), a per-layer VRAM arena holds S resident experts, routing drives deterministic LRU replacement, missed experts are gathered host→VRAM, then resident/cold work is executed with maps. The vendored `r4d_lru.hip` is Apache-2.0; if code is adapted, record that provenance explicitly.

## Mapping gate — mandatory before 1307

Trace Qwen4Exp expert weights from `src/models/qwen4exp.cpp` graph construction through tensor loading, backend buffer placement, MUL_MAT_ID/MMQ dispatch and meta/tensor-split ownership. Identify the narrowest existing abstraction that can represent `backing tensor + resident slots + expert map` without mutating GGUF tensors in unsafe ways.

Review `patches/1235_rd09_q81_activation_cache_foundation`, `1280_qwen4exp_mtp_kpool_alloc`, `1286_draft_local_shared_tensors`, and `1292_kpool_tail_truncate` for allocation/lifetime patterns, but do not confuse K-pool/activation caching with expert-weight caching.

Expected implementation surfaces after mapping: `src/models/qwen4exp.cpp` or generic model loading for policy, the ggml backend buffer/allocation layer for pinned/UVA backing, and `ggml/src/ggml-cuda/mmq.cuh`/MUL_MAT_ID launch path for expert indirection. R9X01 must replace these expectations with exact symbols before code.

## Design requirements

- Cache per layer and per owning rank; no cross-rank implicit sharing.
- Deterministic replacement given identical route stream; no eviction of experts used by the current dispatch.
- Explicit capacity and disable control; zero capacity reproduces baseline exactly.
- Copy on backend stream with correct dependency before GEMM; overlap only after correctness.
- Quantized expert representation stays native; no hot/cold precision mismatch.
- Collect hit/miss, bytes copied, eviction, and cold-compute counters.
- Support a static-frequency baseline before LRU; LRU must beat simpler placement to justify complexity.

## RDNA implications

This idea is mostly `common`; its benefit is governed by PCIe/system-memory bandwidth and cache hit rate more than ISA. RDNA4/RDNA3/RDNA2 kernels need only consume the same resident mapping. Tune gather/copy geometry per generation, but keep cache policy shared. On systems with poor mapped-host access, never execute cold GEMM directly from UVA unless measured; staged DMA may be superior.

## Validation/acceptance

First use `1279_moe_routing_dump` to measure per-layer working-set/hit-rate curves and simulate LRU capacities offline. Reject 1307 early if realistic capacities cannot remove enough host traffic. Then test exact logits/tokens under forced hits/misses/evictions, all-zero/one-hot/Zipf/uniform routes, context reset, MTP, and tensor split. Benchmark PCIe bytes/token and E2E, not cache-manager kernel time alone.

Promotion requires an E2E win at a documented VRAM budget and no allocator/lifetime corruption. If a static top-N placement gives the same result, prefer the simpler design.

## Change Log

- 2026-10-03T01:33:14.272453+00:00 (created-by): Created by codex
- 2026-10-03T01:38:55.959835+00:00 (updated-by): Updated: section:notes
- 2026-10-03T02:18:23.490372+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4211
- 2026-11-04T04:25:17.452821+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:21:27.321188+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:28:10.114234+00:00 (state-transition): State: pending → deprecated
