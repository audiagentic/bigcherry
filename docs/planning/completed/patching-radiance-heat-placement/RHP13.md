---
id: RHP13
order: 40
plan: patching-radiance-heat-placement
state: deferred
created-at: '2026-11-01T22:51:59.877467+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: L
---

# Stage 4: one allocator for engine, host and helper residency (managed radiance core/place patch)

## Description

Owner direction 2026-11-01: heat-map allocation must drive placement in all scenarios through one allocator. Today the radiance engine's heat engine (core/place/heat.*, planner.cpp, mover.*, core/engine.cpp tiering_dispatch) moves experts live between its host pool and its own VRAM (one serving run: 2,720 promotions, 215 demotions, ~2,500 slots lent from the KV cache), while the helpers own almost every expert (24,571 of 24,576) statically and the engine skips them (R3_MOE_WORKER_SKIP_OWNED). Stage 4 extends the stage 1-3 placement authority to engine-executable experts and host-backed residency, so experts can move helper->engine and engine->helper live.

## Steps



## Detailed Solution & Technical Design

The allocator distinguishes execution owner, physical residency and the immutable weight source. The engine mover keeps providing local host<->VRAM mechanics; helper movers (RHP06) keep remote host->VRAM uploads; the common allocator decides both, and RHP11 epochs govern execution-site changes. The engine side must allocate weights its original skip-owned plan never loaded, accounting for the KV-cache and activation-arena slot loans. Changes to radiance core/place (incl. bc_moe_remote_place.h) go through a package-only bigcherry patch.

## Code Samples & Guidance



## Files



## Validation

Card-free allocator tests across tiers; replay of moves helper->engine and back with exact routing identity; RHP06-style forced churn across tiers; RHP12 gate on every declared layout.

## Effort & Risk



## Standards



## Acceptance Criteria

Experts move between engine and helpers without restart with correct budget accounting (including KV and arena loans); one allocator decides all tiers; RHP12 gate passes.

## Notes

Depends on RHP11, RHP06 and RHP04 stage 3. Plan source: GPT staged plan 2026-11-01. Supersedes the tiered host-cache part of RHP07.

Target-version coordination (RV4226, November 18): RUM05 implements this item's unified-residency goal on upstream 2.x by extending native fleet claims with helper reservations and one immutable placement view. No competing allocator or duplicate helper-byte subtraction. Reuse RHP04/RHP09 calibration; keep the initial bump's ownership policy unchanged and scope multi-model reclaim to RUM10 after RUM09. Existing item acceptance/state is unchanged.

Astra RV4229 supersedes the initial migration reservation suggestion in RV4226: target single-model Fleet bypasses its broker. RUM05 preserves existing measured per-BDF admission, exact ordered child-local devices in normal/offline paths and disjoint engine/helper cards. Do not add unused Fleet::grant hooks. RHP13 dynamic tier moves retain their own scope and gates; shared fleet reservations/reclaim are optional RUM10 after a real co-residency requirement.

2026-11-30 RV4817: defer, not abandon owner direction. RUM05 admission does not deliver live tier moves. Retain all original design and acceptance, plus RHP07 conditional host cache and CPU-vs-copy admission design. Reopen only with measured capacity or critical-path need after RHP11/RHP12/RHP16 safety/quality gates, reuse native HeatEngine and epoch authority, no duplicate allocator or unused Fleet grant hooks. RSC26/RSC27 release scope unchanged.

## Change Log

- 2026-11-01T22:51:59.877467+00:00 (created-by): Created by agent

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:58.493983+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4226
- 2026-11-18T01:41:19.665983+00:00 (updated-by): Updated: section:notes
- RV4229
- 2026-11-18T02:21:21.425473+00:00 (updated-by): Updated: section:notes
- RV4817
- 2026-11-30T01:59:57.012749+00:00 (updated-by): Updated: section:notes
- 2026-11-30T02:04:20.609869+00:00 (state-transition): State: pending → deferred
