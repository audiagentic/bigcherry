---
id: RSC15
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-26T05:41:50.993519+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
priority: P3
work: M
---

# Resolve serving settings from one native layout

## Description

The selected layout is the only authored source of serving settings. Machine detection, operational paths and power policy keep their separate roles.

## Steps

- [x] Route inventory and heat advice through the selected native layout.
- [x] Remove site and profile files, assignment parsing, key forwarding and constraints specific to those files. Pass session decisions as typed values.
- [x] Exercise the launcher, installed prefix, host fixtures and offline suite.

## Detailed Solution & Technical Design

Use the inspected layout for named and private configurations. Keep runtime decisions such as measured pool size and handoff names private to the session. Remove the site and profile merge, caps and generic CLI override path. Keep schema and detection available without a model. Integrate the RSC38 cache options independently.

## Code Samples & Guidance

inspected = inspect(selected_yaml)
    values = resolve(defaults, inspected, detected_facts, session_decisions)
    launch(values)

## Files

Serving component, layout CLI and inventory adapter, heat watcher, tests and serving guides.

## Validation

The 11 targeted serving checks passed. The host fixture compared 22 layouts and 24 helper assignments with no differences. Named explain returned the fixture model, GPU facts and ordered ranks. CLI tests rejected all retired inputs. The full offline suite plus the heat watcher passed 5,331 tests with 119 skips and 916 passing subtests. No models or GPUs were needed.

## Effort & Risk



## Standards



## Acceptance Criteria

One YAML supplies serving settings. No legacy readers or aliases remain. Callers, examples and tests use native layout input.

## Notes

Created 2026-11-26 from RSC11 slice E (RSC01 note). Callers named: radiance_inventory.py --explain --set; heat-watch.py --set; resolve() inputs in manifest_writer.cpp. First site-YAML consumer already merged: power-site.yaml (#1630).

2026-11-29, from closed RSC12: owns the three model-constant allow entries for hard-coded model paths in tools/lab/radiance/helper-long-rows.sh, helper-sweep.sh and rad32-perf.sh.

2026-11-30 RV4852: Formalize existing owner/lead deferral. Reopen only actual legacy caller retirement scheduled; retain named --set callers, three hardcoded model path exceptions, exact explain parity and all card-free tests. Native release RSC22-25/RSC27 scope unaffected.

2026-11-30: the three hardcoded model-path guard exceptions transfer to active MEN14 wrapper migration; deferred resolver flags/site-YAML work remains here. CI guard stays strict.

2026-12-28. The owner reopened this item for layout-only configuration. A private deployment must review the memory settings previously supplied by site constraints. Calibration and power policy remain independent. The earlier model-path exceptions moved to MEN14.

## Change Log

- 2026-11-26T05:41:50.993519+00:00 (created-by): Created by bigcherry-2
- 2026-11-26T05:42:15.528279+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-11-29T01:41:06.934464+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4852
- 2026-11-30T03:28:48.177855+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:33:38.724027+00:00 (state-transition): State: pending → deferred
- 2026-11-30T04:08:11.541010+00:00 (updated-by): Updated: section:notes
- 2026-12-28T04:03:26.564786+00:00 (state-transition): State: deferred → in_progress
- 2026-12-28T04:03:42.580620+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-28T04:28:47.046549+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:notes
- 2026-12-28T04:28:52.974496+00:00 (state-transition): State: in_progress → completed
