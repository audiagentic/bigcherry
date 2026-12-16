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

- [ ] One neutral path constant shared by C++ and Python (<work-root>/serving/power/journals and .../serving/pids/engine); no reader of the old path, no shim. The old directories are checked for open power transactions and pid files and moved or deleted by hand when the release lands.
- [ ] Remove the guard's RUM50 entries.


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
