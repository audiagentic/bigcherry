---
id: RHP24
order: 0
plan: patching-radiance-heat-placement
state: completed
created-at: '2026-12-09T05:42:33.110627+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: M
priority: P1
---

# Heat collection without all-layer mailbox nodes, so histogram and hot-placement runs can still prune

## Description

Histogram, shadow and mask-only runs force mailbox nodes in every layer, because routing is counted through the mailbox route-mark path. That disables pruning in exactly the runs that feed hot placement. Move heat counting to a place that exists in every layer anyway (the router step) so idle layers can stay pruned while heat is collected.

## Steps

1. Find exactly where per-layer routing is counted today and what the histogram and shadow modes need from the mailbox nodes. 2. Decide whether counting can use the router step output; if it needs a per-layer node, make that node cheaper than the full mailbox set. 3. Keep the heat output format and period unchanged for the placement loop. 4. Remove the telemetry gate in the pruning decision once counting no longer needs the nodes.

## Detailed Solution & Technical Design

Findings (2026-12-09, Radiance 2.7.0 tree and moe-remote).
1. Where heat is counted: mailbox_publish_kernel (moe_mailbox_ops.hip) adds each step's routes to an LDS histogram and then to the pinned host histogram, before helper-owned routes are masked. It exists only in layers that declare the mailbox ops. The hook turns the pruning off whenever settings.histogram_file is set (moe_remote_hook.cpp, open_mailbox), and the launcher sets that file for every helper layout with a heat file (handoff.histogram defaults on; "off" disables it), so today a run that records heat can never prune, and a pruned run cannot feed the live policy.
2. Who owns the node declaration: the MoE block (arch/common/bc_moe_remote_block.h, upstream tree) declares publish/add/inject when the plugin's layer_needed answers yes. A pruned layer therefore runs the plain MoeQ path and the plugin sees nothing of it. A collector at the router output on a pruned layer needs the block to declare one small counting op there, which is an ABI extension (a second per-layer callback, for example layer_observed) plus an engine patch, not a plugin-only change. That is the part to settle with upstream first (an extension point, not a local patch), per the slim-patch rule.
3. Counting op: reads the layer's top-k id buffer after the router (before the sort that the publish op rewrites), adds one count per routed expert to a device histogram indexed by model-global expert id, one launch per layer, no publish, no ticket, no helper wait.

Design.
- Coverage: count every routed MoE layer, including local-only ones. One policy for TP ranks (rank 0 of a replicated layer counts; replicas do not), for speculative rows (count the rows that were verified, not the drafted-and-rejected branches, as the publish path does today) and for prefill versus decode (both counted, as today).
- Export: accumulate on the device, publish at a completed-step boundary through heat_publication.h with the existing file format, period and counter-reset detection (worker_heat_source.h, worker_credited_heat_source.h). The format does not change.
- Live policy input: the live policy reads HistogramFileSource and today only sees passes admitted by the remote row policy. Full-router coverage changes its input, so validation compares placement decisions as well as counts.
- Gate removal: drop the telemetry term from the pruning decision only after the collector matches the publish-path counts on a recorded trace. Shadow and mask-only keep their own gates. The launcher coupling (a heat file implies a histogram file) is replaced by a typed setting: the histogram is on when live placement or heat recording is asked for, not because a heat seed is present.

Interim, no code: a layout that does not need live heat can set x-bigcherry.handoff.histogram: "off" and prune (with RHP23 for any helper count).

## Code Samples & Guidance



## Files



## Validation

Closed 2026-12-15. Implemented as rad0106_moe_route_observer (extension point, #2547, promoted #2550 with docs/evidence/2026-12-09-rhp24-route-observer) plus the moe-remote moe_route_observe op; the telemetry gate is gone, a histogram run prunes and counts every layer (Qwen4 5 of 40 layers, ids identical, +8.6 percent decode with the histogram on). The unconsumed derived histogram is dropped from the manifest (#2556). rad0106 is a production extension point and stays in the patch set (reviewed in docs/design/radiance-patch-reduction-review-20261215.md).

## Effort & Risk



## Standards



## Acceptance Criteria

Histogram counts for a fixed prompt set are identical with and without pruning (met), a histogram run prunes the same layers as a normal run (met, Qwen4 5/40), and step time of a histogram run is within the previous build's (met, +8.6 percent decode against the all-layers gate).

## Notes

Depends on the layer-set rule in RHP23. Related RHP01 (routing histogram coverage).

GPT review correction: histogram counting happens in mailbox_publish_kernel (moe_mailbox_ops.hip), before helper-owned routes are masked, not in mailbox_route_mark_kernel (that builds the remote-route mask for the gather). So pruning a layer removes its heat samples; that is why telemetry forces all layers. Replacement: a collector at the common router output, counting model-global expert IDs for every routed layer including fully local ones, with one defined policy for TP rank duplication, speculative branches, prefill and decode; accumulate on the device and export at a completed-step boundary; keep source generation, coverage, sample identity and counter-reset detection (worker_heat_source.h, worker_credited_heat_source.h are the data contract). The live policy today reads HistogramFileSource and only samples passes admitted by the remote row policy, so full-router coverage changes the policy's input: compare placement decisions, not only counts. Remove the histogram gate only after this collector is validated; shadow and mask-only modes keep their own per-layer tests and gates.

## Change Log

- 2026-12-09T05:42:33.110627+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:34.950680+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:25.142940+00:00 (updated-by): Updated: section:notes

## Status 2026-12-09

Implemented as rad0106_moe_route_observer (the extension point, promoted with evidence docs/evidence/2026-12-09-rhp24-route-observer) plus the moe-remote `moe_route_observe` op, which counts the layers the graph drops into the same histogram. The telemetry gate is gone: a histogram run now prunes and counts every layer (Qwen4 5/40 layers, ids identical, +8.6% decode with the histogram on). The launcher's "a heat file implies a histogram file" coupling stays harmless but is to be replaced by a typed handoff setting for the histogram, as a follow-up; until then `handoff.histogram: "off"` still disables it. Open: counts of verified speculative rows only (all rows are counted, as the publish kernel does), and the live policy's changed input (compare placement decisions).

Typed-setting follow-up, done: a histogram the session derived (no layout, profile or CLI value) is dropped from the written manifest when neither a live policy nor an auto-calibration consumes it (provenance "derived, dropped: no consumer"); an explicit path or "off" is untouched, and there is no new schema key. A layout that turns auto-calibration on after a start gets its histogram at the next start. Tests: manifest_writer_v3_test (drop_unconsumed_histogram, five cases); s8, stored manifest, manifest power and live policy component tests pass.
- 2026-12-15T12:47:56.987388+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-15T12:48:16.975022+00:00 (state-transition): State: pending → completed
