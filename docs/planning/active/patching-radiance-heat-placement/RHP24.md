---
id: RHP24
order: 0
plan: patching-radiance-heat-placement
state: pending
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



## Code Samples & Guidance



## Files



## Validation

Card-free test comparing counts with a recorded routing trace; one hardware ABBA of histogram on and off on the Qwen4 helper setup.

## Effort & Risk



## Standards



## Acceptance Criteria

Histogram counts for a fixed prompt set are identical with and without pruning; a histogram run prunes the same layers as a normal run; step time of a histogram run on the Qwen4 helper setup is within the previous build's histogram run.

## Notes

Depends on the layer-set rule in RHP23. Related RHP01 (routing histogram coverage).

GPT review correction: histogram counting happens in mailbox_publish_kernel (moe_mailbox_ops.hip), before helper-owned routes are masked, not in mailbox_route_mark_kernel (that builds the remote-route mask for the gather). So pruning a layer removes its heat samples; that is why telemetry forces all layers. Replacement: a collector at the common router output, counting model-global expert IDs for every routed layer including fully local ones, with one defined policy for TP rank duplication, speculative branches, prefill and decode; accumulate on the device and export at a completed-step boundary; keep source generation, coverage, sample identity and counter-reset detection (worker_heat_source.h, worker_credited_heat_source.h are the data contract). The live policy today reads HistogramFileSource and only samples passes admitted by the remote row policy, so full-router coverage changes the policy's input: compare placement decisions, not only counts. Remove the histogram gate only after this collector is validated; shadow and mask-only modes keep their own per-layer tests and gates.

## Change Log

- 2026-12-09T05:42:33.110627+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:34.950680+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:25.142940+00:00 (updated-by): Updated: section:notes
