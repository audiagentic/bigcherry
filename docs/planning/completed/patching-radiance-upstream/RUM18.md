---
id: RUM18
order: 0
plan: patching-radiance-upstream
state: deprecated
created-at: '2026-12-02T02:29:02.840118+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
priority: P3
---

# Upstream reports from the 2.4.1 engine host tests

## Description

File upstream issues for what the 2.4.1 engine host tests showed, with reproductions; no engine patch. Evidence: docs/evidence/2026-12-02-engine-test-triage.

## Steps

1. chat_test deep-schema case crashes with SIGSEGV: the engine refuses a 20,000-level nested tool schema, then the recursive rad::Json destructor overflows an 8 MiB stack; passes with 128 MiB; ask for an iterative release or a bound before the value is built; note that real request paths are bounded (1,024 levels) so it is a test and internal-caller hazard. 2. convert_test: the focused test build omits the inkling2 plugin from RAD_E2E_DEPS (four assertions fail until it is built) and the vision tower assertion needs RAD_WITH_FFMPEG. 3. The memory leak in the kv stream test and any card-test crash notes recorded earlier (test-only, not production) if their evidence is still wanted; link the reproductions.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Each report states the pinned version, the exact test command and the failure line.

## Effort & Risk



## Standards



## Acceptance Criteria

Reports filed or consciously dropped, with the links recorded here.

## Notes



## Change Log

- 2026-12-02T02:29:02.840118+00:00 (created-by): Created by agent
- 2026-12-02T02:29:44.164472+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-12T13:56:11.641999+00:00 (state-transition): State: pending → deprecated
