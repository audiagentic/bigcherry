---
id: GLM12
order: 0
plan: run-glimmer-tp3
state: pending
created-at: '2026-12-21T23:01:53.697524+00:00'
breadth: ''
skill: ''
created-by: claude
priority: P1
work: S
---

# Glimmer GPU fault under the efficient power profile: serve the shipped configs at stock power

## Description

Glimmer TP2 faulted twice on an XTX under the efficient power profile (gfx1100 vddgfx -125 mV), each time with one bit flipped in a kernel address; it has not faulted at stock power (GLM02 notes). The shipped Glimmer configs name no power profile, so a plain start takes the site default, which is efficient on the development host. Gate E is not exposed: it forces stock power.

## Steps

1. Set x-bigcherry.power profile: stock in glimmer15-tp2-xtx-iq8r and glimmer15-tp3-iq8r, with the reason in a comment (a three-line draft was made and never merged).
2. Optional, needs a card window and the owner: run the same requests under efficient to reproduce the fault, and see whether it depends on one card.
3. If it reproduces, decide whether efficient needs a smaller undervolt for this workload or Glimmer stays at stock.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free: config loads and explain shows the stock profile. Card: a long session at stock with no GPU fault line.

## Effort & Risk



## Standards



## Acceptance Criteria

Both shipped Glimmer configs start at stock power, and the choice is recorded here.

## Notes

2026-12-22 (AEDT) step 1 done in the Glimmer KV PR: both shipped Glimmer configs name power profile stock, with the reason in a comment.

## Change Log

- 2026-12-21T23:01:53.697524+00:00 (created-by): Created by claude
- 2026-12-21T23:02:11.931207+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T01:30:15.056292+00:00 (updated-by): Updated: section:notes
