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

Design study, 2026-12-22 (AEDT). Proposed, awaiting the owner's decision; nothing is implemented and the proof run has not been made. Code references are to the Radiance 2.12 bump base (upstream 45bdf760), not yet on main.

**Scope question.** The owner requirement under Acceptance Criteria covers every model, including Flash-Next with its helpers. The split below does not meet it: models without helpers move to upstream's fleet, Flash-Next with helpers stays managed and is still started and stopped by hand.

### Effect for the user

Gained, for models without helpers: one server and one port; a request naming a model loads it; an idle model parks to host RAM and returns without a restart. Conversations in the host KV tier are kept across a park (the engine releases VRAM entries only); an unload drops all.

| Managed today | On the fleet | Smallest way to keep it |
|---|---|---|
| Host KV tier sized automatically (27B 33415 MiB, Glimmer 22853 MiB in recent starts) | off unless stated (prefix-cache-mib) | state it per model; two models need smaller values |
| Host pool sized automatically (27B 10347, Glimmer 7180 MiB) | 0 unless stated (host-pool-mib) | copy both from a managed start's log |
| Undervolt, where a config takes the release default | stock power | none (power control is out of scope for now) |
| Refusal before loading | --check reads the file, not the model; a model that does not fit fails at load with a 503 while others keep serving | none |
| Cards picked by type (ranks) | picked by number (cards) | check the numbers once per machine |
| Start, stop, status from the dashboard (bc-model calls bc-serve) | a process id, SIGTERM, /admin/fleet | bc-model gets a second launch kind |
| GPU lease ends when the model stops | lease held while the fleet runs, even with every model unloaded | accept, or stop the fleet |

bc-serve explain cannot produce the two values: the host KV tier is only sized after the measuring start (explain sees the probe). Take them from a managed start's log.

### Traps in writing the fleet file

- Upstream skips every x- key: a shipped config loads on the stock entry and silently drops all x-bigcherry settings.
- The tune pin becomes the environment variable RADIANCE_TUNE, one value per process. The 27B and Glimmer pin the same value; Qwen4 pins none and would receive theirs in a shared file.
- server.kernels is one list for all models and the first library wins. The merged list puts Glimmer's libraries ahead of some the 27B uses: compare the 27B's kernel selection before trusting its speed.
- Relative model paths must become absolute.

Model names clients use are unchanged (the keys under models).

### Which shipped layouts move

Without helpers (11 of 21 files): Qwen 27B (5), Glimmer (2), Qwen4 (3), Flash-Next on the R9700 alone. With helpers, stay managed: the other 9 Flash-Next files. No Nano config ships yet.

### How much code goes away

Little. session.cpp is 4852 lines; functions that exist only for helpers are about 400 lines, about 600 to 800 with the helper branches inside run and plan_engine_only (estimated by reading, not by a build with them removed). The manifest writer, v2 rules, contract and plan cache (about 15k production lines) stay because Flash-Next needs them. The change is justified by load-by-name and switching, not as a clean-up.

Deletable afterwards, in steps, each a few hundred lines at most (not measured): branches that only run for a managed start without helpers, then the x-bigcherry blocks of the moved configs. The one-model refusal (bc_serving_managed_bind.cpp, native_fleet_config.cpp) stays: the stock entry never reaches it.

Must be converted first: the 11 configs, the bc-model launch and dashboard list, and KL quality runs for those models (upstream's --kld options).

### Proof, one card window of about 20 minutes (not run)

One fleet file with the 27B (qwen27b-tp3-q8, max-model-len raised to 262144) and Glimmer (glimmer15-tp3-iq8r), park: ram, preload: false, prefix-cache-mib 16384 each, host-pool-mib as above, the merged kernel list and RADIANCE_TUNE. --check accepts such a file with both models. The same 20,000-word prompt per conversation:

1. Fleet: load the 27B by name, repeat it (resident baseline), switch to Glimmer, back, and twice more. Record time to first token, cached prompt tokens and /admin/fleet each time.
2. Today: managed stop and start for the same switches; record start time and time to first token.

Go: after a switch back, cached tokens are above zero and the first token is far sooner than stop and start. No-go: a park or restore fails, or host RAM does not hold both. Not covered: decode speed against the single-model start (its own A/B), and Qwen4.

### Decisions for the owner

1. Accept that Flash-Next with helpers is not loaded by name for now, against the requirement below? Recommendation: only as a first stage.
2. Accept stock power and hand-written memory sizes for the moved models? Recommendation: yes.
3. Run the proof, then add the fleet as a second launch kind in bc-model if it passes? Recommendation: yes.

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
- 2026-12-22T06:27:17.764167+00:00 (updated-by): Updated: section:detailed_solution
