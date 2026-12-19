---
id: QFP01
order: 0
plan: patching-qwen-flash-next
state: deprecated
created-at: '2026-10-03T15:20:13.613565+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# 1291 CPU-root one-shot AllReduce for small decode messages (3-GPU, no P2P)

## Description

Patch 1291_ar_cpu_root (evaluated, in production profile): --allreduce cpu-root. f32 messages <= 64 KiB use pinned mapped host slots, per-rank device-advanced epochs and a persistent exact-f32 AVX2 CPU sum worker; GPUs spin on a result epoch; RCCL above 64 KiB. Ranks whose node the meta backend skipped contribute zeros. Graph-capture safe on the small path. Large-message host path exists but is opt-in/off: lost to RCCL in-model at every chunk size (1057 vs ~1450 t/s prefill).

## Steps

1. Fold GPT review findings (req_a956c612be5e4284); fix any BUG items with tests. 2. Measure per-AR critical path after changes. 3. KLD/greedy contract evidence for promotion.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

ABBA decode vs RCCL on deployment profile; greedy identical; graph-capture on; no hang over 1h soak.

## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

Evidence: flashnext-cpuroot-4 ABBA vs auto (-ts 4,4,3 ub1024): no-MTP decode +6.4%, MTP3 +5.1%, greedy identical. Census: 96 ARs/token, 10-40 KB, cpu-root consume wait ~121 us per AR = rank arrival skew (R9700 slowest). Microbench tools/lab/rccl/cpu-root-ar.hip: 3 ranks 10KB 13.8 us vs RCCL 33.1. Related: PGC10 (3-GPU adaptive root/RCCL - this patch is its realisation), RNX11 (AR hardening), review 4210. GPT code review in flight: req_a956c612be5e4284 (memory ordering, spin strategy, fewer PCIe round trips, AR+residual fusion).

2026-10-04 GPT focused review (req_6fe4bcfeef9645a7): BUG (teardown only): bc_cpu_root_free() sets stop=true and joins the CPU worker before synchronizing GPU streams, then frees mapped buffers; destroying a backend with an in-flight small AR can leave bc_cpu_root_consume spinning (hang) or touch freed memory. Fix: synchronize every participating stream/device before stop. OK: producer ordering (block barrier -> writes -> __threadfence_system -> system release of arrive), CPU->GPU publication (release done / system acquire), epoch wraparound (signed distance, O(1) backpressure), per-comm-context isolation for target vs MTP contexts, zero contribution from skipped ranks, graph replay re-arm (epoch advanced by the produce kernel at execution). Latency ideas: (1) drop the consumer's all-thread __threadfence_system after thread 0's system acquire + block barrier (A/B with long bit-exact stress); (2) fuse produce+consume into one kernel (-1 launch per AR, ~30 launches/token - aligns with QFP13); (3) keep the per-rank generation counter in VRAM; worker pinning to an idle P-core before any cache-line repacking.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "SUPERSEDED for current deployment; retain llama branch" was NOT applied; this item stays open. Why: docs/planning/active/patching-qwen-flash-next/QFP01.md:14-38 still requires the review/critical-path contract, graph-safe ABBA and a one-hour no-hang soak; engines/llamacpp/patches/1291_ar_cpu_root/README.md:20-23 reports a real +5-6% llama decode win and greedy identity, not a Radiance replacement. Commit c3b5cb6ce fixes teardown and ba5ada692 promotes the patch, but no current-pin one-hour soak proof was located; superseding this live llama provider is premature. Active items that reference this one: BCOP208, BCOP212, BCOP221, BCOP238, BCOP97, BCOP98, PGC10, PGC11, PGC13, PHA04. Keep 1291 as a separate llama.cpp product feature and finish the explicit teardown/graph/soak qualification before closing its plan.

Deprecated 2026-12-06 (owner direction 2026-12-05: Radiance only, no llama.cpp work). This item's work target is the llama.cpp engine, its patch tree or its measurement recipes; a read-only audit found nothing under engines/radiance that references it. Nothing was deleted: the patch tree, recipes and evidence are unchanged. To revive: set the state back to pending (the planning tool moves it back to active/) and re-check its steps against the current llama.cpp pin.

## Change Log

- 2026-10-03T15:20:13.613565+00:00 (created-by): Created by agent
- 2026-10-03T20:26:47.420667+00:00 (updated-by): Updated: section:notes

## Ledger-events

- chg_20261003_221753_fixed-a-possible-hang-when-shu_6807
- 2026-10-03T22:17:56.460475+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T04:25:49.050383+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:22:16.903345+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:28:30.399215+00:00 (state-transition): State: pending → deprecated
