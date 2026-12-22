---
id: NCK10
order: 0
plan: run-nemochonk-tp3
state: completed
created-at: '2026-12-21T11:49:04.726255+00:00'
breadth: ''
skill: advanced
created-by: codex
work: L
priority: P1
---

# Qualify the RX 6900 XT as a latent MXFP4 expert helper

## Description

Required fourth-card trial after NCK07, using NCK08 finalists for timing. The 6900 XT is an out-of-collective expert helper. Keep attention, KV and the engine on the same three cards.

## Steps

1. Audit rad0002 and the native executor for MXFP4 weight publication, E8M0 scales, 32-wide groups, ungated squared ReLU with tanh clamp 16 and weighted latent accumulation. Add missing gfx1030 decode, verify and prefill support and explicit refusal for unsupported paths.
2. Send 768-wide inputs and return weighted latent contributions before normalization. Test local/remote mixtures, no hits, all hits, top-10 weights, MTP and cancellation. Prove every expert contributes exactly once.
3. Compare off, then 2/4/6/8 GiB budgets drawn first from R9700 experts. Cap at actual availability. Measure unique bytes released after maps, staging, duplicates and workspace.
4. Compare cold-first across layers, concentrated layer ownership and heat-balanced routing with a disjoint evaluation corpus. Measure fixed-context speed before enlarging KV.
5. Verify real helper hits, queue time, transfers, waits, touched layers, host misses and per-card high-water memory. Repeat with expanded cache and pass finalists to NCK11.

## Detailed Solution & Technical Design

Keep the helper outside TP and retain the same logical expert mapping. Prefer skipping empty handoffs. Separate latency per touched layer from per-route work. A budget is an upper bound on residency. Only measured net R9700 savings count toward KV.

## Code Samples & Guidance

Log budget, actual bytes, R9700 free delta, layers owned/touched, routes, p95 handoff, accepted tok/s and sessions for each arm.

## Files

engines/radiance/components/moe-remote/, managed Radiance patches, gfx1030 kernel library, tools/tests/patch and docs/evidence/<date>-nck10-helper/.

## Validation

Compare to libref and same-build helper-off logits and NCK07 quality gates. Check runtime activation, forced routes, 30-minute mixed-load soak, teardown and repeat ABBA on both dense finalists.

## Effort & Risk

Large. gfx1030 support is unproven. If a kernel fails, retain a reproducer and an explicit blocked result. Keep helper work open until resolved or formally dispositioned.

## Standards

Use existing handoff, heat tools and patch tests. Exclusive GPU lease, build and model hashes, no silent host fallback.

## Acceptance Criteria

Publish measured helper-off and four-card results including net KV, quality and latency. Qualify only numerically correct helper paths. A measured loss is a valid result and leaves three cards as default.

## Notes

Implemented experimental native ungated MXFP4 up/down, BF16 latent publication, group-32 re-quantization, gfx1030 device rows, and a deterministic four-budget driver. Offline graph declarations passed at 1/4/16/2048 rows. Verified all 14848 stored expert pairs and R9700-only placement up to 8 GiB. See docs/evidence/2026-12-21-nck10-latent-helper. GPU qualification remains open after A/B.

Initial helper-off matched KL control at 184/184/144 stopped before worker use. Native owner derived a zero host pool, but the engine needed 44.62 MiB more for expert units. Retry at 204 per XTX and with the per-rank rounding correction. No helper verdict yet.

Managed h5204-quality passed helper-off startup but the 2 GiB gfx1030 measurement stopped before engine activation. The worker checked layout at (0,0), which is dense on Nano. Check the first actual routed pair, reject incomplete or absent pairs, preserve the byte comparison. The CPU slot pool fixture passes. Remote execution still requires on-device proof.

Keep the RX 6900 XT off. B global and grouped 2 GiB maps released 642 R9700 units each. They served 29332 and 81498 routes across 94 and 16 requests, respectively. Incremental mean KL .004710 and .005304 failed quality. Earlier cold B fell from about 346 to 316 aggregate tok/s. Stop before larger budgets. Reopen after numerical parity improves. See docs/evidence/2026-12-22-nemochonk/README.md.

## Change Log

- 2026-12-21T11:49:04.726255+00:00 (created-by): Created by codex
- 2026-12-21T11:51:01.969845+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria
- 2026-12-21T15:07:44.487386+00:00 (state-transition): State: pending → in_progress
- 2026-12-21T15:28:39.562880+00:00 (updated-by): Updated: section:notes
- 2026-12-21T16:45:53.182521+00:00 (updated-by): Updated: section:notes
- 2026-12-21T18:13:42.161119+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:39:15.946234+00:00 (updated-by): Updated: section:notes
- 2026-12-22T04:41:34.049735+00:00 (state-transition): State: in_progress → completed
