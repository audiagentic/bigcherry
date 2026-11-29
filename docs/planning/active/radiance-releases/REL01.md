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

The tracker for the release being worked on (owner 2026-11-30). It names the release, the features and plans we are trying to complete in it, and their status. A new upstream Radiance release changes nothing here by itself: work continues on this release until the owner chooses to bump. At that point a new tracker is created for the new release, every incomplete line the owner wants is moved into it with a reason (anything dropped is recorded too), and this one is closed. Linked items keep their own acceptance criteria.

**Release:** Radiance 2.3.0. Latest BigCherry build: bc-radiance-2030.12.4 (installed, Gate E passed, record in #1895). Newest upstream tag seen: v2.4.1, not being worked on yet.

Status 2026-11-30.

| Feature or goal | Plan | Needed before bump | Status |
|---|---|---|---|
| Medium-prompt concurrent prefill and decode batching | VTP59 | yes | quality gate passed on both layouts; closing in #1894; uncovered cases moved to VTP63 |
| Long growing conversations (prod TP3 27B q8) | RSC21 | yes | operator notes merged (#1890); short-timer expiry and RAM resume simulation running; real Claude Code session open |
| Power transaction safety and recovery | PWR15 | yes | zero original cap refusal merged (#1889); refusing a start while a recovery is unfinished follows RSC22; part (a) moved to PWR17 |
| Flash-Next efficient parity baseline, comparison for the bump | ENG09 | yes | run done; evidence PR #1893 queued |
| Fresh-install start: external power profiles, default, power-approve, no platform lease in bc-serve | RSC22 | owner-requested for this release | builds, serving tests 40/40; not merged; real GPU start, host power file and platform launcher change open |
| Built-in settings (card types, calibration seeds, helper profile) moved to YAML files | RSC23 | yes (owner 2026-11-30) | not started |
| Automatic config creation (`bc-serve init`) for Flash-Next and Qwen 27B | RSC24 | yes (owner 2026-11-30) | not started; download and tuning help are later work |
| Configurable timers | RSC25 | yes (owner 2026-11-30) | not started |
| RAM offload on mixed cards (gfx1100 + gfx1201 first; RDNA2 deferred) | RSC26 | yes (owner 2026-11-30) | experimental fix only; data check not built; hang cause open; first hang round approved |
| First-run calibration | RSC27 | yes (owner 2026-11-30) | in-session code merged, not wired to a normal start |

**Not required for this release** (carried unless the owner pulls one in): PWR17 power observations on ordinary starts; VTP63; RSC28 RAM offload with RDNA2 (moved to the next bump by the owner, 2026-11-30); RHP16 apart from first-run calibration; model download and tuning help from RSC24.

Other pending plan items are backlog, not part of this release.

## Steps

When the owner chooses to bump: check each line against its item and evidence, create the new release's tracker, move incomplete lines with a reason, record dropped ones, close this one, then run pin-bump.

## Detailed Solution & Technical Design

One tracker item per release in this plan group. Update a line when its item merges or moves. Adding a feature to the release, or moving one out of it, needs the owner's direction.

## Code Samples & Guidance



## Files



## Validation

Each line is completed in its own item, moved with a recorded reason, or recorded as dropped.

## Effort & Risk



## Standards



## Acceptance Criteria

No line of this release is unaccounted for when the pin moves.

## Notes



## Change Log

- 2026-11-29T23:40:34.909507+00:00 (created-by): Created by agent
- 2026-11-29T23:40:49.206771+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-29T23:51:33.827584+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
