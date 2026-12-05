---
id: RUM29
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-05T22:44:04.295511+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Behaviour checks for what version tracking used to catch: carried helper memory and serving-protocol conformance

## Description

GPT review (2026-12-06) of the 2.5.0 changes found no functional regression and two places where removing version and digest tracking left nothing checking behaviour. Both were read in the code, neither was reproduced.

1. A carried plan reuses the measured resident helper memory (serving/session.cpp, carried->resident.helpers_mib), so a helper build with a larger footprint is admitted on the old figure.
2. Release packaging (tools/bigcherry/release/runtime_assets.py, verify_serving_build) checks only that engine and bc-serve declare serving edition 3.

## Steps

- [ ] Reproduce each concern first; close it if an existing admission or runtime check already catches it
- [ ] If real, correct it where that decision is already made (carried helper memory: compare with the measured footprint of the helpers that came up)
- [ ] Extend an existing test only where needed; no new conformance framework or release gate

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Tests that fail on today's code for each case; no version or digest fingerprinting added.

## Effort & Risk



## Standards



## Acceptance Criteria

- Each concern is reproduced and fixed, or shown not to occur with the evidence.
- No new framework, gate, version or digest tracking.

## Notes

A third finding, a known_broken disposition excusing any failure, is fixed separately (PR 2253). The review also named plugin-extension opportunities for rad0045 (route replay kernel and op), rad0046 (retained E4M3 rows) and rad0054 (FP8 prefill rows): carry them in the RUM26 extension inventory.

## Change Log

- 2026-12-05T22:44:04.295511+00:00 (created-by): Created by agent
- 2026-12-05T22:44:20.826721+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-05T23:43:16.760189+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
