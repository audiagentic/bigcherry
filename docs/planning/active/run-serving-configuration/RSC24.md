---
id: RSC24
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-11-29T22:54:45.752141+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Fresh-machine native YAML: external data, automatic init and configurable timers

## Description

Consolidates RSC23 and RSC25 as gates A and C. Existing automatic config creation is gate B. Each is independently required by REL01.

Owner question 2026-11-30: on a brand-new machine, detect the GPUs and RAM and build base configs that can then be customised. The release holds C++ only, so the tooling is in bc-serve. `bc-serve --detect` already lists cards, VRAM, links and host RAM. No command builds a config; upstream rad-yaml only rewrites chosen command-line settings as YAML and the release does not ship it.

## Steps



## Detailed Solution & Technical Design

bc-serve init MODEL: inspect the model, detect hardware, choose a supported card arrangement and write a minimal native YAML, leaving memory sizes to the engine's and bc-serve's derivations. First Flash-Next and Qwen 27B across different GPU counts. Refuse unsupported combinations with the reason. Do not copy this host's tuned splits to other hardware. Later: C++ model download, tuning help; edit the YAML or use --set.

## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

On an empty work root, init then start serves Flash-Next and Qwen 27B on supported hardware with no hand-edited release file; the written config is editable.

Gate A (former RSC23; independent REL01 requirement): card types data/archs.yaml delivered #1905; calibration seeds data/calibration.yaml now runtime-loaded and packaged by #1932 (715b66728). Preserve both, verify actual installed release and fresh machine use. Finish helper profile runtime YAML beside release, machine override where a choice, no compiled-in copy or TOML reader for those three files. Identify this-host fitted seeds and never require or silently apply them on mismatched hardware. Include REL01 tracked per-card power-site.yaml into power-profiles.yaml migration with RSC22 existing owner/approval/restore. Fresh install without release edits; malformed/missing/override and explain source tests. Existing build-time metadata not runtime config; no blanket TOML removal.

Gate B (original RSC24): bc-serve init MODEL uses native model inspection and detected GPU/VRAM/links/RAM, supported role/shape/budget and minimal editable YAML; no copied host split or second planner, explicit unsupported topology refusal. Empty work root init then start actual Flash-Next and Qwen 27B on supported layouts, no hand edit to release files. C++ release only; download and tuning help are later. RSC22 owns power approval; RSC27 separately owns first-run calibration.

Gate C (former RSC25; independent REL01 requirement): inventory session Timing helper/health 15min, canary 2min, stop grace 60s, quality 90min and intervals, helper stop, detached start 45min, stop wait 10min, measurement 15/30min, runtime guard grace and heat age. Every operator-relevant limit typed YAML with documented default and explain value/source; derive when measurement exists; internal poll sleeps documented as internal, native engine timer keys retained. Short-value card-free tests for every operator limit, invalid/out-of-range and lifecycle/restore behavior; no duplicate timer registry. All A/B/C individually pass before REL01 closure; no carry/drop implied.

## Notes

2026-11-30 found while writing power approval: bc-serve verifies the gpu lease by reading the dev container's agent-lease record, so on a machine without that lease system no power write or approval is possible and a start stays at stock. A new machine needs a lease or owner check that bc-serve provides itself. Not decided or changed. Also fix for a new machine: bc-model is part of the container image, not the release, and it still defaults to efficient.

2026-11-30 owner: automatic config creation is part of the 2.3 release (REL01). Read as bc-serve init and its acceptance criteria; model download and tuning help were not requested for this release and stay later work. The earlier lease note is resolved on the RSC22 branch: bc-serve no longer reads the platform lease.

2026-11-30 RV4894 controlling scope: absorbs RSC23 and RSC25 into independently tracked gates A external data, B init, C timers. Runtime card types and calibration seed YAML delivered (#1905/#1932), helper profile and per-card power migration outstanding; no new installed qualification or pass. REL01 three separate rows retain requirement and status. RSC29 post-bump reductions separate; RSC27 first-run collection remains independent. Execution order A/B/C can proceed independently using existing native parser and owner; no new planner.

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
