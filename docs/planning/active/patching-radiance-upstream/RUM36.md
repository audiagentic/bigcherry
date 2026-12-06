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

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Card-free C++ tests extending the experts, owner-map, serving and worker-slot-pool tests
- tools/tests/serving test for the rule against synthetic receipts using the real selector
- Plan receipts and one short card window per the last step

## Effort & Risk



## Standards



## Acceptance Criteria

- Qwen4 helper layout with no budget key plans and serves at 166 tok/s or better on one stream (6 streams 374 or better, 7k prefill 1.46 s or better), KV capacity unchanged, KLD mean within the floor-arm figure (0.0185 to 0.0189 against the stock reference)
- No numeric tuning constant in the rule; the plan re-derives when cards, KV settings or heat change; the interim knob (budget-mib 1024 plus a cold-first seed) is not shipped in configs
- Flash-Next and no-helper layouts unchanged within noise
- Manifest, verifier and worker report the same owner digest
- The heat comment and log text in experts.cpp match the file form

## Notes

2026-12-07 arms (docs/evidence/2026-12-07-rum36-engine-first-ownership): Qwen4 one stream, hot-first seed: derived 87.5, 12000 MiB 100.0, 1024 MiB 120.2 tok/s; cold-first seed: derived 91.7, 12000 MiB 110.6, 1024 MiB 166.7 (19.9 ms per step, 6 streams 374.5, 7k prefill 1.46 s). Local route share at 1024: 0.696 hot-first, 0.999 cold-first. KLD vs stock at the floor 0.0185 (hot-first) and 0.0189 (cold-first), top-1 0.934, no non-finite. Flash-Next cold-first: 95.3 against 111.7 tok/s (the slow tail takes the hottest and paces the collective).

## Change Log

- 2026-12-06T18:52:44.231513+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T18:53:08.582845+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-06T19:09:20.545481+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
