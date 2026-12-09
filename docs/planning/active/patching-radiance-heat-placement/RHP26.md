---
id: RHP26
order: 0
plan: patching-radiance-heat-placement
state: pending
created-at: '2026-12-09T09:48:40.108487+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Expert layout planner: choose per-layer precision and local experts together, to cut remote heat and layers with remote work

## Description

On an MoE model the engine's VRAM budget decides which experts are local. Remote experts cost helper latency in proportion to how often they are picked (heat), and every layer that holds any remote expert also keeps its mailbox graph nodes (about 1.7 ms a step over 35 pruned layers on Qwen4, 8.6% decode with the histogram on). Today placement (expert_tiered, heat file) picks experts by heat only, ignoring which layers they fall in, and precision is one format for the whole model. Choose layout and precision together: per layer a precision tier and a local expert set, to minimise remote heat mass plus a per-layer cost for layers with any remote expert, within the derived VRAM budget and a measured quality limit.

## Steps

1. Card-free data: per-layer expert bytes at each available format, the heat distribution per layer (heat file), and the free VRAM budget after weights, KV and arch reserve derived from the real planner (no literals). 2. Cost model from measurements: per-layer remote-node cost from the RHP25 profile; remote latency per remote-routed token from existing helper timings. 3. Planner: for given budget, solve (greedy with a knapsack bound is enough to start) per layer: which experts local, which tier; report remote heat mass, layers pruned and predicted step time. 4. Quality: KLD of the chosen mixed-precision layout against the current format; reject layouts past a limit set from the existing noise floor, not a literal. 5. Emit the layout as the existing heat file and a per-layer format map the converter and loader already understand or a typed extension of them. 6. Validate one layout on Qwen4: ABBA against the current helper setup, chosen IDs and chosen-token logprobs, decode and prefill separately.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free unit tests of the planner on recorded heat and byte tables; KLD run; one ABBA window on Qwen4 with histogram off and fixed map.

## Effort & Risk



## Standards



## Acceptance Criteria

A planner command that, for a model and a budget, prints per-layer local set and tier, remote heat mass, pruned layer count and predicted step time; one Qwen4 layout built from it measured against the current setup with no regression; mixed-precision quality recorded.

## Notes

Depends on RHP23 (envelope), RHP24 (heat without full graph), RHP25 (per-node cost). The 27B is dense and not affected. First step is a card-free table of how many Qwen4 layers each precision choice could make fully local.

## Change Log

- 2026-12-09T09:48:40.108487+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T09:48:52.613156+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
