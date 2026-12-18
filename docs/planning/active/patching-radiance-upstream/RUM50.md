---
id: RUM50
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-16T06:01:52.056768+00:00'
breadth: ''
skill: basic
created-by: agent
work: S
priority: P2
---

# State paths and heat names carry no model name

## Description

Work-root state folders are named after one model (flashnext/power/journals, flashnext/pids/engine): serving/power_records.cpp, tools/bigcherry/hardware/power_transaction.py, cli/power_cmds.py, bench/workloads.py. Owner rule: models are not hard-coded in code paths; the config is the source. These are the guard's open allow entries (engines/radiance/model_constant_guard.toml, category D, owner RUM50).


## Steps

- [x] The platform power journals move to <work-root>/power/platform-journals (beside the native power/journals); one spelling per language, a test compares them. No reader of the old <work-root>/flashnext/power/journals, no shim.
- [x] The engine pid file reader (<work-root>/flashnext/pids/engine) is deleted: nothing writes the file any more.
- [x] The guard's RUM50 entries are removed.
- [ ] By hand when the release lands: confirm <work-root>/flashnext/power/journals holds no journal in an active state (applying, applied, rollback_failed, restore_failed), recover it with the previous build if it does, then delete <work-root>/flashnext.


## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

The model-name guard (tools/tests/core/test_model_constants.py) passes with the RUM50 entries removed; the power-transaction and workload tests use the new path.


## Effort & Risk



## Standards



## Acceptance Criteria

No code path names a model for a state path.

## Notes

## Change Log

- 2026-12-16T06:01:52.056768+00:00 (created-by): Created by agent
