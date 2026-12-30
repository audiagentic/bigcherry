---
id: ENG10
order: 0
plan: tuning-radiance-engine
state: superseded
created-at: '2026-11-29T02:21:56.030777+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P3
---

# Dense adaptive KV streaming: prove unmet capacity and transfer economics before implementation

## Description

**Merged into [RSC44](../../completed/run-serving-configuration/RSC44.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Post-bump research only. RSC17 records 1.44–1.60M resident tokens on TP3 Qwen 27B; do not count this delivered gain again or confuse aggregate capacity with single-session context. Establish a real unmet single-card/TP2 or mixed long-session workload after ENG04 resident format tuning. No new allocator, scheduler or production defaults. Close no-go if resident capacity suffices or PCIe cost is prohibitive.

## Steps

1. Reuse ENG09 baseline, RSC17/18 ledger/page tests and ENG04 format decisions. Identify an actual resident capacity or service failure with exact model, supported context and topology; if none, close no-go.
2. Review pinned fork and record commit-level provenance and license. Its single gfx1201 IQ4_XS Q8_0/Q4_0 results are not our performance evidence.
3. Bound missing bytes per step / measured simultaneous H2D rate per rank, including shared PCIe root, TP collectives and overlap. Charge host pin reserve, stage, pool, partial scratch and recurrent state. Compare resident lower-bit alternatives. Agree minimum throughput, TTFT and capacity before prototype; close no-go if bounds fail.
4. If justified, propose separate opt-in implementation, initially TP1; use VTP60 replay/managed benchmarks. No code or default change under this item.

## Detailed Solution & Technical Design

Radiance 2.3 core/kvstream/{plan,carve,bind,mirror,stage,bringup}: sparse CLOCK resolve, host-authoritative mirror, max(ring, one-layer stage), DMA events/ride/tape replay. qwen35 dense deliberately lacks stream capability; qwen4exp_fp8/glm5next support it. Fork uses 256-token pages, dirty eviction/writeback, two packed missing-page layer buffers and next-step prefetch. Prefer existing mirror and layer stage first; only add dual buffering or mixed pool/page table when measured. Split-KV partial/softmax merge is potential reuse, not ABI proof. Phase budgets must fit sealed allocations and mixed prefill/decode, not assume global phase switch. Do not copy fork allocator. Dense scans all relevant pages; CLOCK cannot remove link traffic.

## Code Samples & Guidance



## Files

Radiance core/kvstream/*, core/mem/kv.cpp, core/mem/vram_budget.cpp, arch/common/rad_block_attn_gated_q.h, libr4d/r4d_attn_prefill_split.h, libr4d/r4d_attn_decode_h256_gqa6.hip. Existing evidence: docs/evidence/2026-11-29-tp3-27b-baseline-2030.8 and docs/evidence/2026-11-29-eng09-2.3-baseline. External source registry engines/llamacpp/external-sources.toml if adopting code.

## Validation

Exact current resident baseline, unmet workload, measured link/overlap and per-rank ledger; matched model/dtype/context/power/drafter; actual occupied pages, transfer bytes, aggregate vs single capacity, TTFT/decode gaps. No GPU unless necessary under lease. Later prototype must separately gate CPU softmax oracle (empty/all-masked partitions), ragged pages, COW, cancellation, rollback, stale DMA/tape replay, pin refusal, 1/2/4/8 mixed arrivals, KLD/retrieval and resident/sparse parity; no unsupported rope scaling.

## Effort & Risk



## Standards



## Acceptance Criteria

Record measured go/no-go, exact source/build provenance, resident alternatives, capacity and throughput/latency economics. If go, scope separate implementation with approved thresholds; no bump gate or unqualified production change. Preserve negative results.

## Notes

Source https://github.com/achyudh/llama.cpp/tree/feature/adaptive-kv-stream-rocm pinned b540a4b9b150d06ce9560901dd980a59ec8b49e4 (benchmark 3ef1275ca, base a37cc4610); src/llama-kv-stream.{h,cpp} inspected. Radiance native comparison 3b13fd32. Current main RSC17/18 narrow scope supersedes earlier shared-mode proposal; do not reopen completed RSC16 or duplicate ENG04, XDP02 or bump work. Existing RDNA4 GDN C64, mixed quant attention, LDS barriers and launch cliff helper are not new work. Research conditional P3, no performance guarantee.

2026-11-30 RV4849: Deferred research, not idle conversation KV offload. Reopen only actual unmet supported resident workload after ENG04/RSC26 and measured per-rank link/overlap/RAM economics. Preserve pinned fork provenance, native mirror/stage and independent gates. RSC26 release-critical host tier fault and restoration remain active; no default or allocator change.

## Change Log

- 2026-11-29T02:21:56.030777+00:00 (created-by): Created by agent
- 2026-11-29T02:22:23.831114+00:00 (updated-by): Updated: section:steps
- 2026-11-29T02:22:31.385343+00:00 (updated-by): Updated: section:detailed_solution
- 2026-11-29T02:22:38.855226+00:00 (updated-by): Updated: section:files
- 2026-11-29T02:22:45.867210+00:00 (updated-by): Updated: section:validation
- 2026-11-29T02:22:53.654477+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4849
- 2026-11-30T03:28:23.758077+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:33:10.422147+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:17.827798+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:20.573829+00:00 (state-transition): State: pending → superseded
- 2026-12-30T04:56:28.455019+00:00 (updated-by): Updated: section:description
