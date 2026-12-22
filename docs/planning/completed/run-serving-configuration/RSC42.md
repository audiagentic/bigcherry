---
id: RSC42
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-22T00:47:53.870108+00:00'
breadth: ''
skill: advanced
created-by: claude
priority: P1
work: M
---

# Context length and KV cache size defaults in bc-serve

## Description

An omitted max-model-len means the model's own length (times a stated YaRN factor), lowered only if the KV pool cannot hold it. The KV cache is the largest that fits unless a token amount is given. An explicit max-model-len behaves as today. No model names or lengths in code, no per-version keys, existing stored calibrations stay usable. The model context table is out of scope (owned separately).

## Steps

1. Lead agrees the design.
2. Verify the open points: the receipt field path; whether helper sizing needs the length before the measuring start; the order of generator plugins' own length defaults.
3. Engine patch and component tests.
4. bc-serve changes and tests.
5. Config reference.
6. One card check by the lead: omitted length, yarn without length, kv-cache-tokens, stored restart.

## Detailed Solution & Technical Design

1. Engine (managed patch): when max-model-len is omitted, the wanted length is the trained length, or round(orig x factor) when the resolved rotary is YaRN (rope-scaling yarn:F[:ORIG], or the container's own). A container with no trained length is refused. Static YaRN stays opt-in.
2. Engine: for an omitted length only, the limit becomes min(wanted, tokens one sequence can hold in the resolved KV pool), computed arithmetically from the KV probes after the VRAM budget, so --plan-memory reaches it (it exits before the capacity report). Lowest rank wins. An explicit length keeps today's warning.
3. The measuring start reports the decided length in the engine rank receipt; bc-serve seals it into service.max_context, the same route as ngram-placement auto. Serving starts pass it to the engine, so /v1/models reports the effective limit. The plan key keeps the authored state (absent), so existing explicit configs keep their keys.
4. bc-serve: the native inspector accepts max_context 0 as 'derive' and the session.cpp refusal goes.
5. Cache size: a new native model key kv-cache-tokens (engine option). Absent: the largest pool that fits, as today (ceiling max-num-seqs x limit). Present: the ceiling is that many tokens; the rest stays free for experts. It joins the plan key only when stated. gpu-headroom-mib keeps its meaning (free VRAM to leave) and local configs stop using it to size the cache.

## Code Samples & Guidance



## Files

engines/radiance/patches/<new>/, engines/radiance/components/serving/{session.cpp,serving.cpp,stored_manifest_cache.cpp,config_init.cpp} and their tests, engines/radiance/configs/README.md

## Validation

Card-free tests for length resolution (trained, yarn, yarn:ORIG, container yarn, explicit, no trained length), the clamp, and plan keys unchanged for explicit configs. A card check for the effective limit in /v1/models and a stored restart.

## Effort & Risk



## Standards



## Acceptance Criteria

An omitted length serves the model's own length or the largest that fits and /v1/models reports it; rope-scaling yarn without a length serves the extended length; kv-cache-tokens sizes the cache; explicit configs and their stored calibrations are unchanged.

## Notes

Card check, 2026-12-23, main at 47ab14453 against the same with rad0130. Omitted length: Glimmer 1,048,576, Flash-Next 262,144. 27B with yarn:4: 910,416 (the KV pool), the same after a restart from the stored plan. kv-cache-tokens 500000: served, pool cut from 11.56 to 6.76 GiB on each XTX; 900000000 refused, naming 925,440. Four configs that state their length: same limit, KV capacity, split, short greedy reply and stored-plan key with and without the patch.

Not run: a start from a plan an older build stored. Known limit: a stored derived limit is not lowered when a changed expert ranking later refits a smaller KV pool (RUM57); it needs a mixture-of-experts model whose pool, not its own length, sets the limit, and every shipped config states its length.

## Change Log

- 2026-12-22T00:47:53.870108+00:00 (created-by): Created by claude
- 2026-12-22T00:48:11.685891+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-22T22:37:06.174782+00:00 (updated-by): Updated: section:notes
- 2026-12-22T22:37:12.033044+00:00 (state-transition): State: pending → completed
