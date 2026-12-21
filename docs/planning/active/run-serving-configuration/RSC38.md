---
id: RSC38
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-21T11:01:44.067970+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
priority: P1
work: L
---

# Multi-model autoload: use upstream Radiance's fleet (load by model name, park, idle unload) and thin bc-serve to what upstream lacks

## Description

Owner asked on 2026-12-21 whether bc-serve is too custom and whether upstream functions such as autoloading can be passed through. Upstream Radiance serves several models behind one port (docs/MULTIMODEL.md: on-demand load by the request's model name, park or unload of idle models, idle TTL, groups, hot reload). bc-serve's managed start refuses a config with more than one model (engines/radiance/components/serving/bc_serving_managed_bind.cpp), a scoping choice of RSC02, not a measured rejection. The stock entry (radiance --config) is still in the engine. Related: bc-model regenerates BC_ROOT/configs/NAME.yaml from the release at every start, so a local config change is lost.

## Steps

- 1. Deep design study (no code): inventory every bc-serve and bc-model responsibility; mark keep, replace with upstream, or delete, with file references, line counts and the performance or safety at risk.
- 2. Design the multi-model path: compare (a) stock radiance --config outside bc-serve, (b) bc-serve handing a multi-model config to the upstream fleet with power and lease around it, (c) restart-on-request. Cover power profiles, measured plans, helper processes (Flash-Next), GPU leases, ports, OpenCode model names.
- 3. Smallest disproving run first: one card window, stock radiance --config with the 27B and Glimmer on one port; record switch time, park behaviour, and prefill and decode against the single-model starts.
- 4. Implement the chosen path in slices; delete what it replaces (no legacy, no shims).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Each inventory row cites code. Step 3 records measured switch time and speed per model against the single-model start. Implementation slices pass Gate E.

## Effort & Risk



## Standards



## Acceptance Criteria

Owner requirement (2026-12-21): autoload covers every served model, including Flash-Next with its remote-MoE helper processes (Qwen 27B, Qwen4, Muse Glimmer, Flash-Next, and models added later, from configuration with no model names in code). A request naming a configured model loads it without a manual stop and start; its helpers start and stop with it; single-model speed does not regress; power settings are applied per model and restored; duplicated bc-serve code is removed; a local config change survives a restart.

## Notes

Proposed, not decided: the approach is chosen after the study in step 1 and 2. Existing constraints: budgets derived from the runtime, one bc process at a time documented and not enforced, no legacy readers or aliases, GPU leasing is platform-only and bc-serve must not depend on it.

2026-12-21 (AEDT) cache sizing on installed 2.110.3.0, each config started once at max-model-len 1048576, not load-tested (tokens of cache / longest session). The second size of each raises gpu-headroom-mib by 40% of the limiting rank's measured pool. Qwen 27B bf16_i8: 930,656 / 930,656 and 535,008 / 535,008. Flash-Next bf16_i8: 941,224 / 941,224 and 529,872. Flash-Next i8: 1,283,784 / 1,048,576 and 836,032. Qwen4 i8: 3,131,764 and 1,859,552 (session 1,048,576); Qwen4 bf16_i8 refused: the qwen4exp_fp8 plugin does not serve that packed cache. Glimmer i8: 2,363,200 and 1,383,488 (session 1,048,576). These configs are local, outside releases: the launcher regenerates its config from the release at each start, so they are served directly.

## Change Log

- 2026-12-21T11:01:44.067970+00:00 (created-by): Created by bigcherry-1
- 2026-12-21T11:02:06.193816+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-21T11:02:43.485262+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-21T12:39:23.982201+00:00 (updated-by): Updated: section:notes
