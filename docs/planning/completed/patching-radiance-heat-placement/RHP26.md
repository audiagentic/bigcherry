---
id: RHP26
order: 0
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-12-09T09:48:40.108487+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P3
---

# Expert layout planner: choose per-layer precision and local experts together, to cut remote heat and layers with remote work

## Description

**Merged into [RSC56](../../active/run-serving-configuration/RSC56.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

On an MoE model the engine's VRAM budget decides which experts are local. Remote experts cost helper latency in proportion to how often they are picked (heat), and every layer that holds any remote expert also keeps its mailbox graph nodes (about 1.7 ms a step over 35 pruned layers on Qwen4, 8.6% decode with the histogram on). Today placement (expert_tiered, heat file) picks experts by heat only, ignoring which layers they fall in, and precision is one format for the whole model. Choose layout and precision together: per layer a precision tier and a local expert set, to minimise remote heat mass plus a per-layer cost for layers with any remote expert, within the derived VRAM budget and a measured quality limit.

Context is the third objective (owner 2026-12-09). Every byte of expert weight kept local is a byte not available to the KV cache, so VRAM splits three ways: local experts, precision, and context. The planner takes a target context (or maximises it) as well as speed: for a layout it reports the maximum context and sessions that fit (KV bytes per token from the KV format, e.g. i8 or bf16_i8, over the cards that hold KV) beside remote heat, pruned layers and step time. Moving cold experts to helpers or squashing them is how Qwen4 gains context; pruning is how it keeps the speed.

## Steps

1. Card-free data: per-layer expert bytes at each available format, the heat distribution per layer (heat file), and the free VRAM budget after weights, KV and arch reserve derived from the real planner (no literals). 2. Cost model from measurements: per-layer remote-node cost from the RHP25 profile; remote latency per remote-routed token from existing helper timings. 3. Planner: for given budget, solve (greedy with a knapsack bound is enough to start) per layer: which experts local, which tier; report remote heat mass, layers pruned and predicted step time. 4. Quality: KLD of the chosen mixed-precision layout against the current format; reject layouts past a limit set from the existing noise floor, not a literal. 5. Emit the layout as the existing heat file and a per-layer format map the converter and loader already understand or a typed extension of them. 6. Validate one layout on Qwen4: ABBA against the current helper setup, chosen IDs and chosen-token logprobs, decode and prefill separately.

7. Context accounting: from the same derived budget, KV bytes per token and session for the chosen KV format; give the maximum context and sessions each layout leaves, and let a context target act as a constraint (find the fastest layout that holds it) or as the objective (largest context within a speed floor). 8. Show the three-way frontier (speed, context, quality) for Qwen4 as a table from the planner; pick shipped points from it, e.g. the long-context config.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free unit tests of the planner on recorded heat and byte tables; KLD run; one ABBA window on Qwen4 with histogram off and fixed map.

## Effort & Risk



## Standards



## Acceptance Criteria

A planner command that, for a model and a budget, prints per-layer local set and tier, remote heat mass, pruned layer count and predicted step time; one Qwen4 layout built from it measured against the current setup with no regression; mixed-precision quality recorded.

The planner reports maximum context and session count for every layout and can solve for a given context target; the Qwen4 frontier table (decode speed against context) is recorded; any shipped Qwen4 point has measured context and speed.

## Notes

Depends on RHP23 (envelope), RHP24 (heat without full graph), RHP25 (per-node cost). The 27B is dense and not affected. First step is a card-free table of how many Qwen4 layers each precision choice could make fully local.

Step 1 (card-free, 2026-12-10): layer_tier_table.py and docs/evidence/2026-12-10-rhp26-layer-tier-table. Qwen4 layers are uniform in bytes and heat mass; heat-only placement leaves remote work in all 40 layers (iq4r 1.94 % remote heat, iq8r 10.89 %); making 18 whole layers local at the iq4r budget cuts the layers with remote work to 22 at 39 % remote heat. The cost model (step 2) prices that trade.

Step 2 (card-free table plus one plan measure, 2026-12-10): docs/evidence/2026-12-10-rhp26-frontier-price. iq8r's own planner answer gives a 15.23 GiB experts plane (iq4r 7.62), so step 1's iq8r row was wrong: at its own budget iq8r holds 19/40 layers whole and heat-only leaves 1.36 % remote heat (iq4r 1.94 %). Each whole layer saves 45 us a pass; the first 8 cost 2-3 points of remote heat (iq8r 2.2, iq4r 3.2), past 16 it grows 4-10 points a layer. Context does not change at a fixed experts plane.

2026-12-15 parked: steps 1 and 2 (card-free tier table, frontier priced) are done. The target layout (Qwen4 with helpers) is measured slower than no helper (95 against 229 tok/s, docs/evidence/2026-12-15-qwen4-helper-layouts), and Flash-Next has no layer without remote work. The measured handoff cost per layer (about 58 us fixed, docs/design/radiance-handoff-layer-cost.md) makes whole-layer placement worth about 45 us a layer only where a layer can hand off nothing; the held layer-aware placement (#2938) is the same idea and has no layout to measure on. Reopen if a layout appears where whole layers can stay local.

2026-12-17: ENG21 step 4 holds the reopen condition: a large fixed cost per handed-off layer in a fresh Flash-Next split, and a layout where whole layers can stay local.

## Programme note 2026-12-16

Input from the Qwen4 IQ8R window: a layer in which a helper owns any expert paid about 52 us a step on average (13.71 to 15.39 ms as touched layers rose 3 to 35, helper routes near zero), but those arms also changed ownership, so the figure is a hint. Before a layer-aware planner is built, split Flash-Next's hand-off by stamps and helper route counters and measure net service-time displacement (docs/design/radiance-speed-slices-20261216.md slice 4). Qwen4 IQ8R ships no helper.

## Change Log

- 2026-12-09T09:48:40.108487+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T09:48:52.613156+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T09:52:39.999051+00:00 (updated-by): Updated: section:description, section:steps, section:acceptance_criteria
- 2026-12-15T12:49:08.579724+00:00 (updated-by): Updated: priority='P3', section:notes
- 2026-12-15T20:15:31.194815+00:00 (updated-by): Updated: section:notes
- 2026-12-16T14:06:57.833723+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:41:42.307436+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:17.175336+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:18.910173+00:00 (state-transition): State: pending → superseded
