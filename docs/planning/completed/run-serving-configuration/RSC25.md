---
id: RSC25
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-11-29T23:31:10.241231+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Make bc-serve timers and time limits configurable in YAML instead of compiled-in values

## Description

Owner direction 2026-11-30: timers and other values must be configurable, not hardcoded. bc-serve compiles in its session time limits (struct Timing in session.h: helper and health waits 15 min, canary 2 min, stop grace 60 s, quality 90 min and their intervals), the helper stop timeout, the 45 min detached start limit, the 10 min stop wait, the 15 and 30 min measuring limits and the runtime guard grace and heat age budget. No configuration key or option was found for them. Engine timers such as prefix-cache-ttl are already native YAML keys.

## Steps



## Detailed Solution & Technical Design

Inventory every duration; operator-relevant limits become typed YAML keys (x-bigcherry or the machine file, to be decided) with documented defaults shown by explain; derive from measurements where one exists; internal poll sleeps stay internal and are listed as such.

## Code Samples & Guidance



## Files



## Validation

Card-free tests with short values; explain output.

## Effort & Risk



## Standards



## Acceptance Criteria

Every operator-relevant time limit can be set in YAML, appears in explain with its source, and has a card-free test that uses a short value.

## Notes

2026-11-30 RV4893 superseded by RSC24 gate C. Full timer inventory, typed YAML, explain source and short card-free acceptance retained; required REL01 unchanged. No timer implementation or pass.

## Change Log

- 2026-11-29T23:31:10.241231+00:00 (created-by): Created by agent
- 2026-11-29T23:31:20.536690+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria

## Reviews

- RV4893
- 2026-11-30T05:26:28.784585+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:28:51.831139+00:00 (state-transition): State: pending → superseded
