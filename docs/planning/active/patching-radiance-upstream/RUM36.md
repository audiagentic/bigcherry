---
id: RUM36
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-06T18:52:44.231513+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P0
---

# Engine-first expert ownership: engine ranks keep the hottest experts their VRAM admits, helpers own the remainder

## Description

On Qwen4 (iq8r, DFlash2, tp2 on the XTX pair, R9700 expert helper) the serving plan fills the helper first: the derived helper budget is the helper card's VRAM, so the helper owns 9838 of 10240 expert units, the engine ranks hold 0.64 GB of experts and about 13 GiB per card stays idle. Setting the helper group's budget to the 1024 MiB floor made the plan keep 15.8 GB of experts per engine rank (helper owns 336), with KV unchanged: decode 87.5 -> 120.2 tok/s, ms/step 43.8 -> 23.5, KLD vs stock mean 0.0185, top-1 0.934, no non-finite values (budget 12000: 100.0 tok/s; 20000: 87.0). Decode only improves when the remote route share nears zero, because a step waits at every layer where any token's expert is remote. Rule: derive the engine reservation first (hottest experts, in heat order, that each rank's usable VRAM admits after weights, worst-case KV plan, activations and reserves the plan already computes), then give the helpers only the remainder, bounded by their own capacity; no new constants, re-derived on every start from the real cards, heat and layout. Flash-Next is KV-first with no idle engine VRAM, so the rule should change little there (verify which experts are remote and the split).

## Steps

- Facts seam: extend the existing plan-memory report (rad0011) to emit per-rank placement facts after declare/provider init: usable ledger, non-expert fixed costs, worst-case KV requirement, mandatory local routed bytes, each (layer,expert) unit's aligned rank bytes and remote-skip eligibility
- Owner selection: a pure deterministic function in the serving component; visit globally heat-ranked experts hottest first, reserve each on every rank it needs, skip a non-fitting unit and try the next; pass only the remainder to the existing helper selector (head/tail, share, balance, padded slot capacity); remainder beyond helper capacity goes to the existing native host/disk tier or a typed refusal, never marked remote unserved
- Heat rule (measured 2026-12-07, docs/evidence/2026-12-07-rum36-engine-first-ownership): the shipped seeds are max-count files (smallest value = hottest) and experts.cpp sorts ascending, so a helper takes the HOTTEST first although its comment and log line say coldest-first (they describe raw counts). Orientation is per role: the engine reservation takes the hottest first; the helpers split the remainder; head helpers take the hotter remainder, a slow tail takes the coldest (Flash-Next keeps its shipped seed: cold-first there is -15% decode). One heat form read in one place; fix the comment and log text with the rule
- One authoritative map: manifest writer, verifier and worker startup consume the same final owned pairs; no independent helper-first selection against full budgets; two-pass measure then seal in the session lifecycle with fail-closed nonconvergence
- Card-free tests: synthetic unequal rank costs, exact fit, zero spare, no helper, protected units, helper exhausted, variable stride, tie ordering, missing or inverted heat, owner digest parity worker vs manifest, head-versus-tail orientation
- Cards, one short window: Qwen4 default derived plan with no budget key reaches the engine-first result (owned counts, KV unchanged, decode, KLD vs stock, acceptance); Flash-Next plan counts and decode unchanged within noise; a layout with no helper unchanged; record the plan receipts per layout

- Step 3b (after the first release carrying the rad0011 fields is installed): delete the absent-facts N=0 compatibility branch in session.cpp so an engine that reports no expert room is a refusal ('remeasure'), not a helper-first plan.
- Step 4 (later, separate): route B, the worker reads the manifest's owner pairs instead of recomputing the selection.

## Detailed Solution & Technical Design

Observation that shapes the design: the engine already fills its own VRAM with experts. In vendor core/mem/vram_budget.cpp the elastic space (claimable minus statics) is divided between the KV cache (up to its ceiling) and the experts the engine owns (up to expert_ceiling, the footprint of every expert not masked out as helper-owned); with the helper owning nearly everything the ceiling is tiny, so the card idles (Qwen4 default: 0.64 GB of experts, about 13 GiB idle per rank). So no new engine allocator is needed: the rule only has to hand the helpers a smaller owned set. The measured expert plane of a rank is a fact the planner already computes (vb.experts after the split).

Two-pass shape inside the existing session lifecycle (session.cpp, measuring engine at ~3905-3990):
1. Provisional measure: start the measuring helpers with the smallest owner map the helper accepts (derived, not a constant: the minimum the selector keeps per helper, one unit's padded slot) so that expert_ceiling exceeds the plane; the existing --plan-memory-ranks report then shows, per rank, the elastic expert plane the engine can actually hold (bytes) and the aligned expert unit bytes of that rank's layout.
2. Derive: capacity in units per rank = floor(plane / unit bytes); with tensor-parallel every unit sits on every rank, so the engine-resident count N is the minimum over ranks. The engine reservation is the hottest N units in the engine-first order (hottest first, protected units mandatory local). Pass the remainder, ranked by the existing helper selector (head helpers take the hotter remainder, a slow tail the coldest, balance and padded slot capacity unchanged), bounded by helper capacity. Remainder beyond helper capacity stays on the existing host/disk tier or is a typed refusal.
3. Final measure and seal with that map (the existing second step), so the receipt, the manifest owner pairs and the worker's startup list are the same owned pairs.

Why this is neutral where nothing is idle: Flash-Next (KV-first, no idle engine VRAM) gets plane approximately its current resident count, so N is the present resident set and the helper-owned remainder is unchanged in size; which units stay local follows heat. A layout with no helper skips all of this.

Heat orientation: see the step; experts.cpp's file form and comment/log text change together with the rule; seeds stay as shipped (max-count).

rad0011 rank-record sketch (not applied; patches/rad0011 stays untouched until the bump re-anchors it). In bc_plan_memory_note the per-rank VramBudget `vb` already holds the elastic split (vb.elastic, vb.kv, vb.experts, vb.expert_floor, vb.expert_ceiling after refit_serving_pools). Define the new rank-record field expert_plane_bytes as expert ROOM = vb.elastic - vb.kv (what the card could hold in experts once the session KV is placed; identical in the provisional and final measure because KV does not depend on helper ownership). expert_unit_bytes = the per-card WeightFootprint.expert_unit_max already pushed into p.vram.cards (the padded stride of the largest laid-out unit). Both are added to the gpu.push_back row at the rank-demand writer (next to required_bytes/fixed_bytes/claimable_bytes), always together; the decoder (rank_demand.cpp, #2324) already accepts 5-field or 7-field rows, requires plane <= claimable and unit > 0, and engine_resident_units() = min over ranks of floor(plane/unit), refusing with 'remeasure' if any rank lacks them. The elastic split is computed in vram_budget.cpp (expert_ceiling = footprint of experts not masked as helper-owned), which is why the provisional pass (one slot per helper) is needed: with helpers owning nearly everything the engine would otherwise see a tiny expert_ceiling; the fields report room, not what the current ceiling happens to allow.

## Code Samples & Guidance

Facts seam (extend, not replace, the existing rank-demand record, schema_version 1 kind radiance_p1_rank_demand written by rad0011 bc_plan_memory_done): per gpu entry add expert_plane_bytes (vb.experts after the split, the elastic expert space the engine holds) and expert_unit_bytes (aligned shard bytes of one routed expert on this rank); keep required_bytes, fixed_bytes, claimable_bytes. decode_engine_rank_demand (serving/rank_demand.h) decodes them with the same fail-closed checks (present, positive, unit divides evenly into granted slots, no overflow).

Owner selection (serving/experts.cpp plan_owners and the owner_map.cpp replay): a new input engine_resident_units (the derived N) and the engine-first ranking; the helper candidate list is the global ranking minus the first N engine-first units; everything downstream (roundrobin/tail, balance, slot stride, digest) is unchanged and stays one function that manifest writer, verifier and worker all run, so digests agree.

## Files

engines/radiance/patches/rad0011_plan_memory/patch.py (two added fields in the rank record, plan_memory_done)
engines/radiance/components/serving/{rank_demand.h,rank_demand.cpp,session.cpp (provisional then final measure), experts.cpp, owner_map.cpp, manifest_writer.cpp}
engines/radiance/components/moe-remote/{worker_owners.h,r3_moe_worker.cpp} (same final pairs)
Tests: serving/{experts_test.cpp,owner_map_test.cpp,serving_test.cpp}, moe-remote/{worker_slot_pool_test.cpp,worker_footprint_test.cpp}, tools/tests/serving/test_helper_share_rule.py

## Validation

- Card-free C++ tests extending the experts, owner-map, serving and worker-slot-pool tests
- tools/tests/serving test for the rule against synthetic receipts using the real selector
- Plan receipts and one short card window per the last step

## Effort & Risk

Medium-high. The provisional pass adds one measuring cycle to a cold start (the cached plan stays valid: the plan key covers cards, KV, heat). Risks: provisional ownership too small for a helper to start (find the real minimum card-free in the helper loader); tensor-parallel ranks with unequal planes (the minimum rule is conservative, report the slack); heat file changed between passes (recompute, fail closed on non-convergence). No change to upstream KV, planner or allocator rules; no new constant.

## Standards



## Acceptance Criteria

- Qwen4 helper layout with no budget key plans and serves at 166 tok/s or better on one stream (6 streams 374 or better, 7k prefill 1.46 s or better), KV capacity unchanged, KLD mean within the floor-arm figure (0.0185 to 0.0189 against the stock reference)
- No numeric tuning constant in the rule; the plan re-derives when cards, KV settings or heat change; the interim knob (budget-mib 1024 plus a cold-first seed) is not shipped in configs
- Flash-Next and no-helper layouts unchanged within noise
- Manifest, verifier and worker report the same owner digest
- The heat comment and log text in experts.cpp match the file form

## Notes

2026-12-07 arms (docs/evidence/2026-12-07-rum36-engine-first-ownership): Qwen4 one stream, hot-first seed: derived 87.5, 12000 MiB 100.0, 1024 MiB 120.2 tok/s; cold-first seed: derived 91.7, 12000 MiB 110.6, 1024 MiB 166.7 (19.9 ms per step, 6 streams 374.5, 7k prefill 1.46 s). Local route share at 1024: 0.696 hot-first, 0.999 cold-first. KLD vs stock at the floor 0.0185 (hot-first) and 0.0189 (cold-first), top-1 0.934, no non-finite. Flash-Next cold-first: 95.3 against 111.7 tok/s (the slow tail takes the hottest and paces the collective).

Design written 2026-12-07 by bigcherry-2 from the helper-share-rule review and a read of vram_budget.cpp, session.cpp measuring flow and the rad0011 rank record. Open points to settle before delegating: the provisional minimum owner map, and where unit bytes per rank are first known (provider init) so the report can carry them.

Draft-window check (2026-12-07 AEDT, installed 2050.7.0, floor arm q4bmincf, fixed depth 7 vs draft-window adaptive): Qwen4 one stream 169.3 vs 123.4 tok/s (engine 195.2 vs 137.0), 6 streams 379.6 vs 349.7, prefill unchanged; drafted/accepted 0.40 (fixed, about 3 of 7 per step) vs 0.48 (adaptive, more steps for the same tokens). Flash-Next fn0: adaptive changes nothing (identical draft counters, 112.2 vs 111.9 tok/s). Fixed depth 7 stays for Qwen4. The final window runs one depth-3 arm (q4d3) on the new plan, since the bundled DFlash2 depth must be 3 or 7.

## Change Log

- 2026-12-06T18:52:44.231513+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T18:53:08.582845+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-06T19:09:20.545481+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-06T19:33:54.435368+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:files, section:effort_risk, section:notes
- 2026-12-06T20:17:40.393130+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-06T21:03:36.604630+00:00 (updated-by): Updated: section:notes
