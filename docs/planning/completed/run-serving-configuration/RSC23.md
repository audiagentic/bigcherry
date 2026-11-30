---
id: RSC23
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-11-29T22:54:40.849632+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
priority: P1
---

# Externalise the other data compiled into bc-serve (card types, calibration seeds, helper profile) as YAML files

## Description

Owner direction 2026-11-30: nothing hardcoded; YAML, as the engine uses. Besides power profiles (RSC22), bc-serve compiles in engines/radiance/archs.toml (card types), components/serving/calibration.toml (seeds, several matched to this host's layout names) and helper_profile.toml (helper settings written into the manifest). Move them to YAML data files shipped beside the release and read at run time, with machine overrides where a value is a choice. Seeds fitted to this rig must not silently apply to or be required on other hardware.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria

Each of the three is a YAML file read at run time, with no compiled-in copy and no TOML reader left for it; values specific to this host are identified; a fresh install needs no edit of release files.

## Notes

2026-11-30 RV4892 superseded by RSC24 gate A. Runtime card types #1905 and calibration seeds #1932 implemented; helper profile and per-card power migration remain open. All original YAML/fresh-install acceptance stays mandatory REL01. No full gate pass.

## Change Log

- 2026-11-29T22:54:40.849632+00:00 (created-by): Created by agent
- 2026-11-29T22:55:18.197601+00:00 (updated-by): Updated: section:description, section:acceptance_criteria

## Reviews

- RV4892
- 2026-11-30T05:26:20.819476+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:28:23.011663+00:00 (state-transition): State: pending → superseded
