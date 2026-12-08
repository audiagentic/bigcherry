---
id: ENG11
order: 0
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-08T11:37:39.305808+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: reproduce managed 200 tok/s baseline

## Description

Qualification slice, not a second implementation owner. Coordinate RSC35 and RUM36; evidence PR 2470, opt-in PRs 2445/2453/2454.

## Steps

Reconcile private runtime against current pin/main. Verify 2x7900 XTX + R9700, IQ8R, 336 helper units, U2 DFlash2 d3, artifacts, graph winners and placement. Run repeated isolated baseline with fresh plans and exclusive GPU lease.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Compare output IDs and top logprobs, repeat single/multistream tests, record engine/wall rates and step timing.

## Effort & Risk



## Standards



## Acceptance Criteria

Reproduce 200.229 tok/s within measured repeatability at matched quality or document exact blocker; report managed artifact identity and placement. No activation implied.

## Notes

Programme: Qwen4 DFlash2 tree and persistent speculation (ENG11–ENG17; final serving acceptance RSC37). Prerequisites: coordinate RSC35 and RUM36. Unblocks hardware comparisons in ENG12–ENG17 and RSC37. ENG12 declaration work and ENG14 offline prototype may proceed independently.

## Change Log

- 2026-12-08T11:37:39.305808+00:00 (created-by): Created by agent
- 2026-12-08T11:44:33.732714+00:00 (updated-by): Updated: section:notes
