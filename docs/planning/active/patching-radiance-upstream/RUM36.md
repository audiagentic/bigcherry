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
- Heat convention: resolve the ascending-versus-hot-first ambiguity between the helper experts code and the heat tools (state which file form each input is; do not reverse blindly)
- One authoritative map: manifest writer, verifier and worker startup consume the same final owned pairs; no independent helper-first selection against full budgets; two-pass measure then seal in the session lifecycle with fail-closed nonconvergence
- Card-free tests: synthetic unequal rank costs, exact fit, zero spare, no helper, protected units, helper exhausted, variable stride, tie ordering, missing or inverted heat, owner digest parity worker vs manifest
- Cards, one short window: Qwen4 default derived plan equals the 1024-floor result (owned counts, KV unchanged, decode, KLD vs stock, acceptance); Flash-Next plan counts and decode unchanged within noise; a layout with no helper unchanged; record the plan receipts per layout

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

- Qwen4 helper layout with no budget key plans and serves at the floor-arm result or better, KV capacity unchanged, KLD mean at or below the floor-arm figure
- No numeric tuning constant in the rule; the plan re-derives when cards, KV settings or heat change
- Flash-Next and no-helper layouts unchanged within noise
- Manifest, verifier and worker report the same owner digest

## Notes



## Change Log

- 2026-12-06T18:52:44.231513+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T18:53:08.582845+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
