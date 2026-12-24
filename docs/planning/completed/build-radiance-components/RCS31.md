---
id: RCS31
order: 0
plan: build-radiance-components
state: completed
created-at: '2026-12-23T15:27:05.789395+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: S
---

# A radiance composition of clean source fails on a skipped patch edit

## Description

`apply_patch` checks an edit's guard before its anchor, as an unanchored search. A guard that matches text another edit added reports "already-applied", changes nothing and leaves the composition green. It dropped `rad0082` `kv-cache-engine-cpp-4b` from shipped builds, and an edit in #3610.

Radiance composers that start from clean source (`workspace.materialize`, `patch.source`, `compose_check.materialize_tree`) now fail on such a skip. `runtime_inputs.composed_source` is not checked: it also composes released refs, which keep the old guard.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

`tools/tests/patch/test_skipped_edits.py` in the patch-offline `unit-tests` job composes every named radiance source and experiment and expects no skips; its cases cover a skip within one patch and across patches, a harmless second application, and llama.cpp building as before. Composing all 218 source and experiment combinations of both engines before and after: llama.cpp output identical, radiance changed only where `rad0082` is included.

## Effort & Risk



## Standards



## Acceptance Criteria

A radiance edit hidden by another edit's text fails the composition and is named. No list of allowed skips. `rad0082` `kv-cache-engine-cpp-4b` applies, so copies finished in `Engine::flush_copies` count in copy_batches, copy_ms, copy_ms_max and copy_bytes.

## Notes

llama.cpp, found 2026-12-24, not fixed: patch 1348's `mtp-deferred-final-flush` is skipped in all 34 `bigcherry` compositions, because its guard also matches the longer message of `mtp-deferred-ahead-boundary`. From reading the code, the first MTP draft after a prompt is lost or made from incomplete state; output text should be unaffected. Not run. llama.cpp is outside the check for now.

Other llama.cpp skips: 0200 (record-include-and-blas-type-helpers, four blas *-migrate edits), 0830 (two reduce-telemetry *-migrate edits), 0840 hybrid-provider-context-field, 1275 ar-small-atomic-include.

2026-12-24 (AEDT) closed by bigcherry-3: merged in #3615, shipped in bc-radiance 2121.0.2. `skipped_edit_error` is called by the three clean-source composers and by the fork generator, and `rad0082` `kv-cache-engine-cpp-4b` has the corrected guard. The llama.cpp skips above stay recorded here and are not fixed: llama.cpp work is paused.

## Change Log

- 2026-12-23T15:27:05.789395+00:00 (created-by): Created by agent
- 2026-12-23T15:27:14.122311+00:00 (updated-by): Updated: section:description, section:validation, section:acceptance_criteria, section:notes
- 2026-12-24T08:11:06.031840+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:48.794107+00:00 (state-transition): State: pending → completed
