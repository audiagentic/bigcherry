---
id: RSC23
order: 0
plan: run-serving-configuration
state: pending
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



## Change Log

- 2026-11-29T22:54:40.849632+00:00 (created-by): Created by agent
- 2026-11-29T22:55:18.197601+00:00 (updated-by): Updated: section:description, section:acceptance_criteria
