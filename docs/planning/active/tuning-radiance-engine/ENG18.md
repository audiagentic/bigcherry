---
id: ENG18
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-08T22:52:24.721438+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Use what Radiance 2.6.0 already provides: close the unused-feature gaps

## Description

Radiance 2.6.0 has 174 server options; our configurations set 21. Several unused ones cover work we planned to build ourselves. For each gap decide: nothing needed (our setting or our own feature already covers it), a settings change, or code. Prefer settings; write code only where a measurement shows a gain that settings cannot give. Owner, 2026-12-09: find the gaps, plan, GPT does detailed design and implementation, and see whether anything is needed at all.

Survey (config files only so far; the effective launch arguments still have to be checked, and defaults may already be on):

Stage 1, drafting on the served dense 27B (drafter is DFlash2): tree drafting (num-speculative-tokens above 7, up to 15; upstream measured a 7 chain 71.1 tok/s against a 13-node tree 87.4 on one R9700; we run 3), draft-min-accept, draft-max-lanes, draft-short-from, draft-window adaptive with draft-depth0.

Stage 2, memory and long sessions on the 27B: prefix-cache-mib/save/ttl against our own RAM cache, state-cache-dtype f16, checkpoint-policy/dtype/dir, tp-attn-split rows, shard-attn, long-prefill-token-threshold, prefill-span, prefill-room-gate, busy-prefill-chunk.

Stage 3, Flash-Next and other MoE: draft-depth adaptive and draft-depth-load, draft-suffix, draft-hybrid, draft-expert-placement, expert-stats/profile/pin-top, CPU tail, kv-resident streaming, disaggregated prefill.

Stage 4, Qwen4: which of ENG13 tree width, ENG15 adaptive confidence and ENG17 drafter work is already covered upstream. Upstream has no tree form for qwen4exp.

## Steps

1. Per stage, GPT writes the design: effective current argv, each option's upstream behaviour and preconditions (silent fallbacks named), whether our patches or components duplicate or block it, verdict none/settings/code.
2. Measure candidates on the served layout: several prompts, one and several streams, decode and prefill/TTFT separately, output compared; confirm from the graph or counters that the feature actually engaged.
3. Implement what measures better with no regression; delete our code that an upstream feature replaces.
4. Review after each stage before starting the next.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Per stage an evidence page with the verdict table and measurements; any settings change passes the serving canary and Gate E.

## Effort & Risk



## Standards



## Acceptance Criteria

Every option listed has a recorded verdict; accepted changes show a gain with no regression; engagement is proven, not assumed.

## Notes



## Change Log

- 2026-12-08T22:52:24.721438+00:00 (created-by): Created by agent
- 2026-12-08T22:52:37.752747+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
