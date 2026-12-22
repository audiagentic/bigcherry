---
id: GLM12
order: 0
plan: run-glimmer-tp3
state: completed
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

2026-12-22 (AEDT) diagnostic for the reproduction run (step 2): rad0077_aql_karg_shadow, re-anchored on 2.11.0 (RUM63), experiment tier-karg-shadow in engines/radiance/recipes.toml, config models.<name>.aql-karg-shadow: "on" (off by default, not in the production set). When a queue faults it compares the kernel-argument slot the card reads with the host's copy, which separates a bit flipped in the argument memory from one flipped after the card read it (equal slots do not prove what the card read). Not yet built into a lane or run on a card.

2026-12-22 (AEDT) step 1 done in the Glimmer KV PR: both shipped Glimmer configs name power profile stock, with the reason in a comment.

2026-12-22 (AEDT) completed: both shipped Glimmer configs start at stock power (#3371). Steps 2 and 3 (reproduce under the efficient profile) were optional and are not done; the fault is not explained.

## Change Log

- 2026-12-21T23:01:53.697524+00:00 (created-by): Created by claude
- 2026-12-21T23:02:11.931207+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T00:36:10.104949+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:29:03.846396+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.668411+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:32.153856+00:00 (state-transition): State: pending → completed
