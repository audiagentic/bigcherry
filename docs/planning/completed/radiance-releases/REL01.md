---
id: REL01
order: 0
plan: radiance-releases
state: completed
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

**Release:** Radiance 2.3.0. Latest BigCherry build: bc-radiance-2031.1.0 (installed). Newest upstream tag seen: v2.4.1, not being worked on yet.

Status 2026-11-30.

| Feature or goal | Plan | Needed before bump | Status |
|---|---|---|---|
| Medium-prompt concurrent prefill and decode batching | VTP59 | yes | quality gate passed on both layouts; closed in #1894; uncovered cases moved to VTP63 |
| Long growing conversations (prod TP3 27B q8) | RSC21 | yes | operator notes merged (#1890); short-timer expiry and RAM resume simulation done; Claude Code accepted at max effort, 256K context and a 100K thinking budget once the reasoning-effort map was added (#1910); a finished multi-turn max-effort session was not run (each turn thinks for minutes); done in effect |
| Power transaction safety and recovery | PWR15 | yes | zero original cap refusal merged (#1889); PWR15(b), refusing a start while a recovery is unfinished, in progress (bigcherry-2); part (a) moved to PWR17 |
| Flash-Next efficient parity baseline, comparison for the bump | ENG09 | yes | done; evidence merged (#1893) |
| Fresh-install start: external power profiles, default, power-approve, no platform lease in bc-serve | RSC22 | owner-requested for this release | merged (#1896); a real start from the installed release applied the host default profile (efficient) and restored it at stop; the container's bc-model change is the container owner's |
| Built-in settings (card types, calibration seeds, helper profile) moved to YAML files | RSC24 gate A (former RSC23) | yes (owner 2026-11-30) | card types done (#1905: read at run time with rapidyaml from the release's data/archs.yaml); calibration seeds now runtime YAML in #1932 (data/calibration.yaml); helper settings and per-card power settings (power-site.yaml into power-profiles.yaml) open; installed fresh-machine gate not yet qualified |
| Automatic config creation (`bc-serve init`) for Flash-Next and Qwen 27B | RSC24 gate B | yes (owner 2026-11-30) | not started; download and tuning help are later work |
| Configurable timers | RSC24 gate C (former RSC25) | yes (owner 2026-11-30) | not started |
| RAM offload on mixed cards (gfx1100 + gfx1201 first; RDNA2 deferred) | RSC26 | yes (owner 2026-11-30) | experimental fix only; data check not built; hang cause open (first approved hang round ran once and failed; a kernel-argument diagnostic, rad0077, is built); restore from RAM seen working |
| First-run calibration | RSC27 | yes (owner 2026-11-30) | in-session code merged, not wired to a normal start |

**Not required for this release** (carried unless the owner pulls one in): PWR17 power observations on ordinary starts; VTP63; RSC28 RAM offload with RDNA2 (moved to the next bump by the owner, 2026-11-30); RHP16 apart from first-run calibration; model download and tuning help from RSC24.

Other pending plan items are backlog, not part of this release.

**Known release-number error:** a breaking-change marker on #1896 raised the Radiance line to 2031 while the pin is 2.3.0 (2030). 2031.0.0, 2031.0.1 and 2031.1.0 exist and cannot be unpublished. The manifest and the release-line checks accept the 2031 major only while the pin is below it (`release_line.ACCEPTED_OVERRUN_MAJORS`). Delete that entry in the pin-bump PR that takes the pin to 2.4.x (2040), and add a test that fails while a listed major is not above the pin. Pull request titles with `!` or a BREAKING CHANGE line are now refused.

**Release install note:** a release that adds a new class of shipped file (data/archs.yaml in 2031.1.0) is refused by the previous release's bc-release, which does not know the member. Install it with the bc-release inside the new archive (Gate E does).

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

2026-11-30: former VTP63 uncovered concurrency cells now VTP60 serving stage, still expressly not required for this release. Shared campaign plan in NEXT_EXECUTION_ROADMAP.md reduces repeat runs but does not change any required gate.

2026-11-30 owner: complete what is easy in 2.3 and push the rest to REL02. Kept in 2.3: RSC24 gate A (data files; done with #1970), RSC26 steps 2-3 (tier-on clean under the failing load at the new efficient, and the same-build on/off on the growing-conversation return, with kv-tier-verify), the tier staying off by default unless the owner decides otherwise. Moved to REL02 (reason: larger work, not needed for a clean 2.3 serving release): RSC24 gate B (bc-serve init) and gate C (configurable timers), RSC27 (first-run calibration), and RSC26 step 4 (tier on by default). Already done for 2.3: VTP59, RSC21, PWR15, ENG09, RSC22, PWR18, the R9700 undervolt fix (-100 mV) and the XTX 2500 MHz efficient profile from the 27B power matrix.

Review the REL02 carry review: current published line 2031.7.0; RSC21/PWR15/PWR18 completed #1969, data gate A implementation #1970 owner treats done. #1974 explicitly carries RSC24 B/C, RSC27 and tier default decision to REL02; RSC28 already carried. Retain RSC26 steps 2-3 on 2.3: twice clean efficient failing-load runs, matched on/off growing conversation with verify, correct metrics and replies. Gate E #1975 for 2031.4/5 is prior evidence, not proof tier-on. Close tracker after retained gates recorded; no implicit carry/drop.
2026-11-30 REL01 closed (lead; owner: complete 2.3). Every line is completed or moved with a reason. Completed: VTP59, RSC21, PWR15, ENG09, RSC22, PWR18, RSC24 gate A (data files, per-card power, host overrides; shipped in bc-radiance-2031.6.0/2031.7.0), RSC26 for 2.3: the GPU hang was the R9700 -125 mV undervolt (efficient now R9700 -100 mV, XTX 2500 MHz; docs/evidence/2026-11-30-r9700-undervolt-hang and -27b-power-matrix); with the tier on, the formerly failing load ran clean twice for 600 s at the new efficient with kv-tier-verify all; a pushed-out 57K conversation returned in 3.37 s from host memory (verify_checked 10,632, verify_failed 0, reply equal to the VRAM resume) against 26.76 s recomputed with the tier off (PR #1979). Moved to REL02: RSC24 gates B and C, RSC27, RSC26 step 4 (tier on by default; off in 2.3), RSC28. Installed and gated: bc-radiance-2031.7.0.

## Change Log

- 2026-11-29T23:40:34.909507+00:00 (created-by): Created by agent
- 2026-11-29T23:40:49.206771+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-29T23:51:33.827584+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-11-30T03:23:50.675100+00:00 (updated-by): Updated: section:description
- 2026-11-30T05:27:01.398205+00:00 (updated-by): Updated: section:description
- 2026-11-30T06:05:10.632187+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:21:42.887539+00:00 (updated-by): Updated: section:notes
- 2026-11-30T10:39:25.508881+00:00 (updated-by): Updated: section:notes
- 2026-11-30T11:14:06.889072+00:00 (updated-by): Updated: section:notes
- 2026-11-30T11:14:11.908810+00:00 (state-transition): State: pending → completed
