---
id: RSC24
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-29T22:54:45.752141+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Native runtime timers and operator configuration

## Description

Remaining gate C: expose operator-relevant native runtime limits in typed YAML. A/B delivered; retain historical verification and regression obligations.

## Steps

Inventory helper/health (15 min), canary (2 min), stop grace (60 s), quality (90 min and intervals), helper stop, detached start (45 min), stop wait (10 min), measurement (15/30 min), runtime guard grace and heat age. Preserve native timer keys; document internal polling.

## Detailed Solution & Technical Design

Use existing configuration registry. Derive limits from measurements where available; document defaults and sources.

## Code Samples & Guidance



## Files



## Validation

Short-value card-free tests for each operator limit, invalid/out-of-range values, lifecycle and restore behaviour.

## Effort & Risk



## Standards



## Acceptance Criteria

Every operator-relevant limit is typed YAML with documented default and explain value/source. No duplicate timer registry.

## Notes

2026-11-30 found while writing power approval: bc-serve verifies the gpu lease by reading the dev container's agent-lease record, so on a machine without that lease system no power write or approval is possible and a start stays at stock. A new machine needs a lease or owner check that bc-serve provides itself. Not decided or changed. Also fix for a new machine: bc-model is part of the container image, not the release, and it still defaults to efficient.

2026-11-30 owner: automatic config creation is part of the 2.3 release (REL01). Read as bc-serve init and its acceptance criteria; model download and tuning help were not requested for this release and stay later work. The earlier lease note is resolved on the RSC22 branch: bc-serve no longer reads the platform lease.

2026-11-30 RV4894 controlling scope: absorbs RSC23 and RSC25 into independently tracked gates A external data, B init, C timers. Runtime card types and calibration seed YAML delivered (#1905/#1932), helper profile and per-card power migration outstanding; no new installed qualification or pass. REL01 three separate rows retain requirement and status. RSC29 post-bump reductions separate; RSC27 first-run collection remains independent. Execution order A/B/C can proceed independently using existing native parser and owner; no new planner.

2026-11-30 gate A done for 2.3: card types, calibration seeds and helper settings are release data files read at run time (#1905, #1932, #1964), per-card power is a devices section of power-profiles.yaml (#1966), and a work root can override each data file (#1970, shipped in bc-radiance-2031.6.0). Gates B (bc-serve init) and C (timers) move to REL02 by owner direction; this item stays open for them.

2026-12-18: A #1970, B #1984. Both-model empty-root init/start receipt not located; no fresh pass claimed. Remaining work C.

2026-12-22 (AEDT): user decided: keep the timers as defaults, shorten them, allow config overrides ("New defaults are better"). Built on node/rsc24-limits: x-bigcherry.limits, one table; defaults helper ready 3 min, health 10 min, canary 90 s, quality 30 min, measuring engine 15 min; measuring helper 15 min and stop grace 60 s unchanged (stop grace is decided after the RSC38 swap test). `start` and `stop` wait for the sum of the phases' limits. Longest recorded starts: health 222 s (one stalled Glimmer load 616 s would now be refused), measuring engine 210 s, canary 29 s, KL run 209 s.

2026-12-23 (AEDT): gate C shipped in #3433 (x-bigcherry.limits, shorter defaults, explain and start log show value and source). Checked card-free: lane build, component tests, host scheduler step, tools tests. Not run: a card start under the new limits and an installed-release receipt. Stop grace (60 s) stays as it was; it is to be revisited after the RSC38 swap test.

## Change Log

- 2026-11-29T22:54:45.752141+00:00 (created-by): Created by agent
- 2026-11-29T22:55:23.048122+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:acceptance_criteria
- 2026-11-29T23:22:21.655745+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:55:05.989087+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4894
- 2026-11-30T05:25:42.480823+00:00 (updated-by): Updated: section:title
- 2026-11-30T05:25:49.999483+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:25:57.651652+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:26:05.174661+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:26:13.256454+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:27:28.686139+00:00 (updated-by): Updated: section:description
- 2026-11-30T10:19:28.777527+00:00 (updated-by): Updated: section:steps
- 2026-11-30T10:32:54.717685+00:00 (updated-by): Updated: section:notes
- RV9842
- 2026-12-18T09:01:00.934370+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:acceptance_criteria, section:validation, section:notes
- 2026-12-22T08:50:00.530032+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:43:54.125129+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:43:55.691699+00:00 (state-transition): State: pending → completed
