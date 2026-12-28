---
id: PWR17
order: 0
plan: run-power-efficiency
state: superseded
created-at: '2026-11-29T23:21:22.263816+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P2
---

# Record power observations on every ordinary native start (CPU, sensor source, typed status, warnings)

## Description

**Merged into [PWR03](../../active/run-power-efficiency/PWR03.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Split from PWR15 (closure audit 2026-11-30, finding a) so PWR15 can close on its transaction safety work without hiding this gap. Not needed for the next engine bump. The portable probe (tools/bigcherry/hardware/power_probe.py) already reports CPU power observations and typed statuses (supported, unsupported, unreadable, not_permitted); the native owner does not. An ordinary bc-serve start records general host and GPU facts (session.cpp) and power receipts carry device addresses (power_records.cpp), but neither records CPU power observations or a source and status per power field, and the native probe (power_linux.cpp) mostly turns a missing or unreadable optional control into an empty value or a start failure.

## Steps

1. Extend the existing start host facts and power receipt records with CPU power observations and, per power field, its source and a typed status. 2. Optional absent or unreadable features warn and do not fail a start; an explicitly requested unsupported change still refuses before any write. 3. A reported zero cap is recorded as invalid or unavailable (the apply refusal is already done in PWR15). 4. Cover with fake-sysfs cases in the existing native tests.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Card-free native tests with fake sysfs trees: missing sensor, permission failure, unsupported control, observe-only start, zero cap. No power writes.

## Effort & Risk



## Standards



## Acceptance Criteria

Every ordinary start records device address, source and status per power field and the CPU power observation; a missing sensor, a permission failure, an unsupported feature and intentional observe-only are told apart; no write sequence or restore behaviour changes.

## Notes

2026-12-19 DEFERRED (owner approved). Resume with the next joules-per-token measurement.

## Change Log

- 2026-11-29T23:21:22.263816+00:00 (created-by): Created by agent
- 2026-11-29T23:21:32.977776+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-19T07:42:11.262342+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:34:20.034621+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:14.795099+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:20.089001+00:00 (state-transition): State: pending → superseded
