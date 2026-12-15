---
id: RHP25
order: 0
plan: patching-radiance-heat-placement
state: completed
created-at: '2026-12-09T05:42:38.202879+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: M
priority: P1
---

# Cheap idle remote-MoE nodes: measure per-node cost (about 12 us estimated), then early-out or fuse in layers with no remote work

## Description

When experts are spread across all layers (to share load and free VRAM for context) no layer can be pruned, so each mailbox node must cost less. The Qwen4 gap suggests about 12 microseconds per extra node (1.69 ms over 140 nodes), an estimate: no per-node profile exists. Measure first, then make a layer with no remote work in a step cost close to nothing (device-side early-out or fusion with the neighbouring op).

## Steps

1. Per-op profile on the Qwen4 helper setup with pruning off and on: time of moe_mailbox_publish, add and inject per layer, and the dependency gap each adds (final profile table per rank only; tables are cumulative). 2. Establish the floor per graph node on the AQL backend. 3. Read what each node does when the layer has no remote rows in the step. 4. Pick early-out, fusion into neighbouring ops, or both; keep outputs bit-identical. 5. Re-measure with experts spread over all layers.

## Detailed Solution & Technical Design

Measured 2026-12-09 (docs/evidence/2026-12-09-rhp25-node-cost): every ordered dispatch follows the previous one after 3.16 us whatever the kernel is (kernels as short as 1 us), so a node costs at least 4 us. An idle remote-MoE layer is six dispatches costing 45 us per decode pass (publish 16.1 us, route_mark 2.4, add_wait 3.4, add_finish 1.8, inject_init 1.0, inject 1.2, plus 19 us of gaps); the floor for six dispatches is about 25 us. The dropped-layer counting kernel costs 5.3 us. The 1.1 ms per pass that pruning saves on Qwen4 (28 layers) matches the measured +8.6% decode. Design direction: (1) fuse the add pair, the inject pair and route_mark into fewer dispatches (each fused dispatch saves 3.2 us), keeping outputs bit-identical; (2) read what publish does for a layer whose step has no helper-owned route and early-out what is not the ticket handshake. Both need a card-free equivalence test on recorded mailbox traces before any hardware run.

## Code Samples & Guidance



## Files



## Validation

Closed 2026-12-15. Measured cost of idle remote-MoE nodes recorded (#2557, docs/evidence 2026-12-09 RHP25); one prepare dispatch removed from the fused-gather inject op (#2565). The handed-off layer cost was then measured per operation on the engine (docs/design/radiance-handoff-layer-cost.md, #2938, #2947): about 58 us a layer independent of the number of calls, five ordered dispatches per empty fused layer; the early-out, device-resident-header and kernel-merge candidates were each estimated at 5 to 10 us a layer and closed there, with the chained-dispatch conversion recorded as a closed candidate with its first step. Layer-aware placement (#2938 design) is held.

## Effort & Risk



## Standards



## Acceptance Criteria

Per-node cost recorded with a profile (met: #2557 and the per-op table of #2947); the measured step reduction from the one dispatch removed (#2565); no new tunable literal; remaining candidates closed with their estimates, reopened only with a harness-measurable gain.

## Notes

Related VTP55 (trace-gated mailbox launch chain), RAD43, QFP13 (launch-gap bound kernels).

GPT review corrections. The 12 us figure is an aggregate ratio (1.69 ms over 140 nodes), not a measured per-node cost or an AQL floor: one mailbox operator can hold several kernels, memsets and dependency edges. First measurement: a serial AQL chain of no-op kernels against the same number of real mailbox operations, separating dispatch gaps, GPU execution and waits. What an idle node does today: publish validates the ticket and generation, sets flags, may stage activations and scans route IDs; add is NOT empty, it still computes the local gather and the shared-expert contribution and finishes the pass; inject clears the remote mask and runs an inject kernel that returns early. A device-side early return does not remove the dispatch packet or its ordering dependency, so it will not recover the whole cost. Order: (1) no nodes at all for statically ineligible layers (RHP23); (2) for eligible layers fuse ownership tests and publication prep into existing routing work and share remote-route metadata with the local gather and inject path; (3) keep exact ticket, helper completion and consumed-record semantics. Test fused and unfused gathers, trunk and draft layers, TP consumer and non-consumer ranks.

## Change Log

- 2026-12-09T05:42:38.202879+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:40.052692+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:30.213049+00:00 (updated-by): Updated: section:notes

Inject half landed (2026-12-09): the fused-gather inject op (a TP engine's decode and verify step) runs wait, rmask clear, route mark and the injection counter's start as one block and one dispatch (mailbox_inject_prepare_kernel), three dispatches fewer per layer. Qwen4 5/40 whole-helper, same-main ABBA with dispatch stamps: dispatches per pass 919 to 904, chosen token IDs identical, pass span 1 to 2 percent shorter (the wait for the helpers, about 90 us a layer, dominates the kernel and hides part of the saved gaps). The add half (mailbox_add_prepare_kernel for the add op's slot maps on a step of up to 1024 slots; the path Flash-Next takes) is parked on branch perf/inject-prepare-fusion: Flash-Next decode +0.8 percent mean (never slower) but its output identity is not proven; it needs a unit harness comparing output hashes of the prepare kernel against the old launches on recorded mailbox traces, including the 1024-slot boundary.
- 2026-12-15T12:48:02.318477+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-15T12:48:22.258342+00:00 (state-transition): State: pending → completed
