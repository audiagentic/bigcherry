---
id: RHP23
order: 0
plan: patching-radiance-heat-placement
state: completed
created-at: '2026-12-09T05:42:27.982286+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Remote-MoE graph nodes follow the placement plan: any helper count, live placement, no initial-map snapshot

## Description

Whether a layer gets remote-MoE mailbox nodes (publish, add, inject) is decided once at startup from a snapshot of the initial owner map, and only when exactly one helper exists, no histogram, shadow or mask-only mode is on and no helper has faulted (moe_remote_hook.cpp, layer_map_wait.h graph_layers). Qwen4 gained 1.69 ms a decode step from this (14.90 to 13.20 ms, 177 to 200 tok/s, identical output; docs/evidence/2026-12-09-qwen4-rate-gap) because helpers own experts in only 5 of 40 layers. The owner wants multiple helpers, live hot placement and expert spreading usable on any MoE model config. Make the per-layer decision a property of the placement plan, not of one model or one helper, with no initial-map snapshot and no helper-count gate.

## Steps

1. Read the GPT review of this design (session in the ENG18 follow-up) and settle the layer-set rule: layers the plan may place any expert in (heat plan: those with a non-local owner; live moves on: every layer unless the plan bounds them). 2. Delete the helper_count == 1 and telemetry gates once items RHP24 (heat counting) and the multi-helper check below hold. 3. Expose the rule as a generic option under x-bigcherry.handoff (schema, docs, defaults derived from the plan, no literals). 4. Prove on a two-helper and a three-helper config (Flash-Next 2xtx and 4gpu) that the chosen layer set, output text, chosen IDs and top-k logprobs equal the current build. 5. Define and test what happens when live migration gives a pruned layer an owner (rebuild, re-capture, or never prune when live moves are enabled) before enabling pruning with live placement.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Closed 2026-12-15. Merged: the layer-set rule from published helper ownership for any helper count (#2530 removed the compile-time option, #2537 stage 1), card-free tests for 1, 2 and 3 helpers, heterogeneous owners and an unknown owner id; canary on Flash-Next 4gpu (3 helpers) with the histogram off: remote graph layers 49/49, chosen ids identical in 8 of 8 launches (docs/planning note of #2541). Qwen4 helper setup kept 13.2 ms a step with identical output. The histogram gate that kept every layer is gone through RHP24 (#2550).

## Effort & Risk



## Standards



## Acceptance Criteria

Pruning applies with any number of helpers and is decided by the placement plan (met, #2537); a multi-helper Flash-Next config produces identical chosen ids to the previous build (met, 8 of 8); Qwen4 helper setup keeps 13.2 ms a step and identical output (met); no new legacy path. Live helper-to-helper moves keep the envelope; engine-to-helper migration is not implemented and stays with the parked RHP11.

## Notes

Related: RHP11 (live migration), RHP09 (placement policy), RAD23 (helper count as a runtime value), RUM36 (engine-first ownership), RUM26. The compile-time option was removed in PR 2530, which only applies pruning in the narrow case above.

GPT review (2026-12-09) corrections. (1) The layer set is a graph eligibility envelope, fixed once per graph generation: the layers that may legally hold a helper-owned expert. The sealed initial helper-owned layer set is already a valid upper bound with several helpers and with helper-to-helper live moves, because placement_candidate_valid() (worker_epoch.h) forbids changing an expert between engine-local and helper. So live placement does NOT need every layer; only engine-to-helper migration (not implemented) would widen it. The heat file must not be the mask: it chooses which experts to place, not which layers may ever be remote. (2) The helper_count == 1 check is stricter than the layer rule needs (bootstrap publishes ownership before registration, the engine snapshots after all helpers register, helper zero seals the filtered map). Lift it with card-free multi-helper envelope tests and a Flash-Next canary. Snapshot must be taken from the sealed effective ownership, not the pre-filter registration. (3) Live policy today is only supported with one engine rank, tail placement and a final zero-share tail helper (worker_policy_config.h live_policy_arrangement_supported); TP/multi-rank and head-only live placement are unvalidated: a separate project. (4) Keep the bc_remote_layer information flowing into HyperConn so a local layer keeps its gather, all-reduce and reducing write (the cause of the first failed prune). (5) Config: a typed placement definition in the serving manifest fed from x-bigcherry.handoff, checked against graph-builder capability; no second interpretation inside the plugin; unknown eligibility keeps the nodes or refuses startup. Changing a previously local-only layer to remote needs a new graph generation after admission closes and drains.

Status 2026-12-09 (stage 1, PR 2537): the envelope comes from the published helper ownership for any helper count; card-free tests cover 1, 2 and 3 helpers, heterogeneous owners and an unknown owner id. Canary on Flash-Next 4gpu (3 helpers: XTX pair head, 6900 XT tail) with the histogram off (x-bigcherry.handoff.histogram: "off"): remote graph layers 49/49 (every layer of that layout has a helper-owned expert, so nothing prunes there), chosen IDs identical in 8 of 8 launches. With the default histogram on, the telemetry gate keeps every layer, so no helper layout prunes until RHP24.

## Change Log

- 2026-12-09T05:42:27.982286+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:29.846874+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:20.098767+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:47:51.634888+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-15T12:48:11.706990+00:00 (state-transition): State: pending → completed
