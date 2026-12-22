---
id: RUM36
order: 0
plan: patching-radiance-upstream
state: completed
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

## Detailed Solution & Technical Design

Observation that shapes the design: the engine already fills its own VRAM with experts. In vendor core/mem/vram_budget.cpp the elastic space (claimable minus statics) is divided between the KV cache (up to its ceiling) and the experts the engine owns (up to expert_ceiling, the footprint of every expert not masked out as helper-owned); with the helper owning nearly everything the ceiling is tiny, so the card idles (Qwen4 default: 0.64 GB of experts, about 13 GiB idle per rank). So no new engine allocator is needed: the rule only has to hand the helpers a smaller owned set. The measured expert plane of a rank is a fact the planner already computes (vb.experts after the split).

Two-pass shape inside the existing session lifecycle (session.cpp, measuring engine at ~3905-3990):
1. Provisional measure: start the measuring helpers with the smallest owner map the helper accepts (derived, not a constant: the minimum the selector keeps per helper, one unit's padded slot) so that expert_ceiling exceeds the plane; the existing --plan-memory-ranks report then shows, per rank, the elastic expert plane the engine can actually hold (bytes) and the aligned expert unit bytes of that rank's layout.
2. Derive: capacity in units per rank = floor(plane / unit bytes); with tensor-parallel every unit sits on every rank, so the engine-resident count N is the minimum over ranks. The engine reservation is the hottest N units in the engine-first order (hottest first, protected units mandatory local). Pass the remainder, ranked by the existing helper selector (head helpers take the hotter remainder, a slow tail the coldest, balance and padded slot capacity unchanged), bounded by helper capacity. Remainder beyond helper capacity stays on the existing host/disk tier or is a typed refusal.
3. Final measure and seal with that map (the existing second step), so the receipt, the manifest owner pairs and the worker's startup list are the same owned pairs.

Why this is neutral where nothing is idle: Flash-Next (KV-first, no idle engine VRAM) gets plane approximately its current resident count, so N is the present resident set and the helper-owned remainder is unchanged in size; which units stay local follows heat. A layout with no helper skips all of this.

Heat orientation: see the step; experts.cpp's file form and comment/log text change together with the rule; seeds stay as shipped (max-count).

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

One window on the bump candidate answers whether engine-first placement costs speed on Flash-Next: stored-plan engine-first against the single-pass fallback, A B A B. A measured regression is fixed or recorded with its cause; then close.

2026-12-22 (AEDT): the A/B window above was not run; the owner dropped it. No speed claim is made for engine-first against the single-pass fallback.

## Notes

2026-12-07 arms (docs/evidence/2026-12-07-rum36-engine-first-ownership): Qwen4 one stream, hot-first seed: derived 87.5, 12000 MiB 100.0, 1024 MiB 120.2 tok/s; cold-first seed: derived 91.7, 12000 MiB 110.6, 1024 MiB 166.7 (19.9 ms per step, 6 streams 374.5, 7k prefill 1.46 s). Local route share at 1024: 0.696 hot-first, 0.999 cold-first. KLD vs stock at the floor 0.0185 (hot-first) and 0.0189 (cold-first), top-1 0.934, no non-finite. Flash-Next cold-first: 95.3 against 111.7 tok/s (the slow tail takes the hottest and paces the collective).

Design written 2026-12-07 by bigcherry-2 from the helper-share-rule review and a read of vram_budget.cpp, session.cpp measuring flow and the rad0011 rank record. Open points to settle before delegating: the provisional minimum owner map, and where unit bytes per rank are first known (provider init) so the report can carry them.

2026-12-15 review. Merged: facts seam rad0011 (#2788), engine-first derivation from measured ranks (#2801), helpers keep their experts when the ranks could hold every one (#2920), per-reservation host-pool budget (#2933), heat form declared (#2935). Flash-Next now converges to engine-first (engine_units 1045, host pool 4773 MiB). Remaining acceptance must be rewritten: the Qwen4 numbers (166 tok/s) assumed a helper layout that is now measured slower than no helper (95 against 229 tok/s, docs/evidence/2026-12-15-qwen4-helper-layouts), and the open question is the Flash-Next step that went 136.1 to 131.0 tok/s when release 23.2 switched from single-pass fallback to engine-first. Next slice: a 23.2 engine on the 23.1 stored plan, or 23.2 with the fallback restored, one window, decides if engine-first costs 4 percent on Flash-Next. Close the item when that is answered.

2026-12-19 rewritten (owner approved): the Qwen4 166 tok/s target is obsolete because the shipped Qwen4 layout uses no helper.

Completion 2026-12-22 (AEDT): engine-first expert ownership is merged and has been in service since before 2.11. The remaining A/B compared releases that are now outdated and was not run. Closed as no longer needed by owner decision.

## Change Log

- 2026-12-06T18:52:44.231513+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T18:53:08.582845+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-06T19:09:20.545481+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-06T19:33:54.435368+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:files, section:effort_risk, section:notes
- 2026-12-15T12:46:20.601211+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:11.765494+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-22T08:26:03.426241+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- 2026-12-22T08:26:03.689163+00:00 (state-transition): State: pending → completed
