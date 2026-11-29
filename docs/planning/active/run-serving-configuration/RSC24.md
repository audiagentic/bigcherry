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

# bc-serve init: build an editable base config for a model from the detected GPUs and RAM (then downloads and tuning help)

## Description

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

## Notes

2026-11-30 found while writing power approval: bc-serve verifies the gpu lease by reading the dev container's agent-lease record, so on a machine without that lease system no power write or approval is possible and a start stays at stock. A new machine needs a lease or owner check that bc-serve provides itself. Not decided or changed. Also fix for a new machine: bc-model is part of the container image, not the release, and it still defaults to efficient.

2026-11-30 owner: automatic config creation is part of the 2.3 release (REL01). Read as bc-serve init and its acceptance criteria; model download and tuning help were not requested for this release and stay later work. The earlier lease note is resolved on the RSC22 branch: bc-serve no longer reads the platform lease.

## Change Log

- 2026-11-29T22:54:45.752141+00:00 (created-by): Created by agent
- 2026-11-29T22:55:23.048122+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:acceptance_criteria
- 2026-11-29T23:22:21.655745+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:55:05.989087+00:00 (updated-by): Updated: section:notes
