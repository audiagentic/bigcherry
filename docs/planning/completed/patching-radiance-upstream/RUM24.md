---
id: RUM24
order: 0
plan: patching-radiance-upstream
state: deprecated
created-at: '2026-12-04T22:11:09.899146+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P2
---

# RUM22 follow-up: qualify gfx1030 exact TP2/TP4 collective family through libr2

## Description

Parent RUM22; cross-reference RUM19. The gfx1030 engine-role TP path lacks native all_reduce; helper-only projections do not require it. Audit evidence: docs/evidence/2026-12-05-gfx1030-allreduce. Do not enable archs.yaml engine role from row compilation alone.

## Steps

1 Derive complete exact-family dependency closure and preserve other unavailable rows without silently dropping required kernels. 2 Component compile/link and native registry declaration of host/P2P, TP2/4, exact/overlap bands; reject reachable stubs. 3 Queued gpu3 ttl15m command leases, scalar rank-order FP32 sum then BF16 round oracle, Qwen4 D2048 and DeepSeek D5120 at rows1/2/4/8/32/64 plus TP4 boundary rows256/257 and102/103; repeat and guards. A single-card virtual-rank unit is not cross-device transport proof. 4 Separate mixed-card host-mailbox lifetime/capture/visibility test before claiming actual TP; full required engine row inventory and declare/start/canary before engine-role enablement.

## Detailed Solution & Technical Design

Reuse the pinned libr4d exact all-reduce family via the existing libr2 build-tree component mechanism. TP2 needs ar_oneshot_2rank_exact_host (plus overlap twin); TP4 needs ar_oneshot_4rank_exact_host through 524288 elements and ar_twoshot_4rank_exact_host above, divisible by64 through268435456, plus overlap twin. Payload BF16 for Qwen4/DeepSeek; shared kernels also support FP16/FP32. Four-unit scratch compilation passed gfx1030, but ar_entry still references 33 r4d symbols after subtracting the three exact launcher objects. Some are host config; missing device dependencies include gather, lossy and fused families, max_blocks/wht6_dims. Existing registry tests only top-level launch address, so simply adding ar_entry exposes unsupported fused launch wrappers. Smallest build: factor the existing shared entry/lifecycle along the exact-family boundary through a managed rewrite/component, retaining existing owning implementations and no private dispatcher, so exact rows and their init/fini/chain have no reachable stub. Keep missing other families unavailable by existing registration mechanism. Do not copy a new registry or change vendor/pinned sources.

## Code Samples & Guidance



## Files

engines/radiance/components/libr2/{units.txt,CMakeLists.txt,r2_registry.cpp}; existing shared libr3 declaration/rewrite mechanism as needed; component-owned exact-family rewrites/test; archs.yaml engine role only after independent full-engine qualification.

## Validation

Audit compiled r4d_ar_entry and exact TP2/N-rank one/two-shot units for gfx1030 using current libr2 rewrite/compatibility layer, all exit0. Product linking, native row availability, leased scalar oracle and actual cross-card TP remain unproved and must be measured by implementation.

## Effort & Risk



## Standards



## Acceptance Criteria

Exact family is available through libr2 without a reachable stub; native declaration/issue at real model message geometry passes scalar oracle and guards; other unavailable families are not accidentally advertised. Actual TP transport and gfx1030 engine-role acceptance require separate measured multi-card and full-start evidence; helper targets do not gain a collective requirement.

## Notes

2026-12-06: deferred. Existing gfx1030 helper work does not need engine-side tensor parallelism; reopen only for a deployment that does.

## Change Log

- 2026-12-04T22:11:09.899146+00:00 (created-by): Created by agent
- 2026-12-05T23:43:37.083451+00:00 (updated-by): Updated: section:notes
- 2026-12-12T13:56:32.062602+00:00 (state-transition): State: pending → deprecated
