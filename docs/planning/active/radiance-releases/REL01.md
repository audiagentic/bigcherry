---
id: REL01
order: 0
plan: radiance-releases
state: pending
created-at: '2026-11-29T23:40:34.909507+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P0
---

# Radiance 2.3 release tracker: what must close before the next bump, and what carries over

## Description

One tracker per Radiance release line (owner 2026-11-30). It lists what must close before the next bump and what carries over. The linked items keep their own acceptance criteria; this item only records membership and status. At the bump, close this item and open the next release's tracker, moving every unfinished line into it with a reason.

Snapshot 2026-11-30 (pin 2.3.0).

**Must close before the bump** (close the 2.3 work, no added features):
- VTP59: bf16_i8 quality scores; the untested cases get their own record.
- RSC21: real Claude Code session against a test server; short-timer, small-context expiry and RAM resume simulation (replaces the overnight pause). The operator write-up is merged (#1890).
- PWR15: zero original cap refusal merged (#1889); refuse a start while a power recovery is unfinished (after RSC22 merges). Part (a) moved to PWR17.
- ENG09 Flash-Next efficient parity baseline of the 2.3 build, as the comparison for the bump (run done; evidence PR #1893).

**Owner-requested for this release** (fresh-install start):
- RSC22: external power profiles with a default, power-approve, no platform lease in bc-serve; then the host's power profile file, a real start from an empty work root, and the platform launcher change.

**Carried over, not blocking the bump**: RSC23 (externalise other built-in data), RSC24 (bc-serve init), RSC25 (configurable timers), RSC26 (RAM offload on mixed cards including RDNA2; approved first hang round runs after the 2.3 GPU work), RHP16 (first-run calibration, among its other scope), PWR17 (power observations on ordinary starts).

Other pending plan items are backlog, not part of this release.

## Steps

At bump time: check each must-close line against its item and evidence, move unfinished lines to the next tracker with a reason, close this one, then run pin-bump.

## Detailed Solution & Technical Design

Update the lines when an item merges or moves. A new line under 'must close' needs the owner's direction.

## Code Samples & Guidance



## Files



## Validation

Every must-close line is completed in its own item or moved with a recorded reason.

## Effort & Risk



## Standards



## Acceptance Criteria

No 2.3 line is unaccounted for when the pin moves.

## Notes



## Change Log

- 2026-11-29T23:40:34.909507+00:00 (created-by): Created by agent
- 2026-11-29T23:40:49.206771+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
