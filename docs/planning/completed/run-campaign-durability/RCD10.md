---
id: RCD10
order: 10
plan: run-campaign-durability
state: deprecated
created-at: '2026-09-26T00:52:23.945064+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P1
work: M
---

# Accept v1, migrate active qualification work and retire the lab queue

## Description



## Steps

Consolidated from RCD08/RCD09 (2026-11-20):
- Preserve verified harvest: deterministic/idempotent explicit-path harvest; committed evidence bound to exact run/session/attempt/record digest; re-verify record/patch/validation/contract identity; reject dirty/staged canonical destinations and contract drift; require committed verified evidence plus planned-session completeness for review-ready; reuse existing statistical contract estimator; never stash/add-A/auto-promote.
- Preserve observability contracts: durable event reconnect is lossless from sequence N; status/logs are executor-independent public contracts; status/metrics are rebuildable projections and never authority; live hardware/process telemetry uses stable IDs; operational wake policy is separate from scientific FAIL; scientific FAIL cannot result-drive retries.
- Keep retirement of shell watchers/legacy queue gated on real end-to-end cutover and soak proof, not offline software tests alone.

Single dormant campaign/cutover owner. Retain RCD02 exact attempt identity, stable allocation/evidence, bounded output and termination, disk/stall policy, verified harvest, typed preflight and failure classification. RCD03: real dev Slurm/MUNGE, accepted GRES, cgroup/fallback, exact allocation, no accounting service, full scientific series. RCD07: durable operation/DAG and artifact bindings, resume/parity, host-exclusive timing until preregistered isolation gate. RCD11: exact local/remote allocation, production coexistence/exclusive windows, crash recovery and Windows staging. RCD12: dynamic GPU discovery, accepted stable IDs/GRES/cohort and topology drift refusal. Each historical acceptance and validation remains a distinct required gate when this work is reopened; do not claim host acceptance or retire working local paths.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Run `PYTHONPATH=tools python -m pytest -q tools/tests/jobs/test_harvest.py tools/tests/jobs/test_report.py tools/tests/jobs/test_status_projection.py tools/tests/jobs/test_service_control_plane.py` for the consolidated software boundaries. Also require real dev Slurm/hardware acceptance, a complete planned series through submit/execute/harvest/report, evidence/report parity, incident/recovery runbook proof and soak before retirement. Hardware and soak remain pending until measured receipts exist; planning cleanup alone supplies no such proof.

## Effort & Risk



## Standards



## Acceptance Criteria

- offline jobs suite and real Noble scheduler reference remain green;
- every currently required dev capability is real-accepted or explicitly unsupported;
- incident/recovery behavior matches the runbook;
- one full planned series completes without shell queue/watcher intervention;
- committed evidence/report parity is confirmed;
- active operational docs no longer instruct agents to use the old queue before archival.

RCD10 owns RCD08/RCD09 residual cutover acceptance. Harvest is deterministic/idempotent and exact-path; committed evidence identity is verified; dirty/staged canonical destinations, validation/contract drift and incomplete planned sessions fail closed; review-ready requires committed verified evidence; estimator policy is reused; no automatic promotion or broad staging occurs. Durable events reconnect losslessly from sequence N. Status/logs are executor-independent; projections are rebuildable and non-authoritative. Stable-ID process/telemetry and agent-wake policy separate operational failures from scientific FAIL; scientific FAIL does not trigger retries. Offline tests must pass, and real dev/gateway/Slurm series acceptance plus soak remains a separate required gate before queue/watcher retirement.

All applicable RCD02/03/07/11/12 historical acceptance and validation apply independently; no activation without actual durable remote campaign need.

## Notes

Consolidated from active RCD08 and RCD09 on 2026-11-20 via RV4247. Their source records remain preserved after supersession; this does not claim real dev/Slurm/hardware/soak acceptance. Legacy shell watcher/queue retirement is still gated on RCD10 end-to-end receipts.

2026-12-18: historical source items superseded; retained requirements are not completed.

2026-12-19 plan pass: deprecated, not completed. The Slurm jobs service (tools/bigcherry/jobs) is untouched since 2026-10-23 and agent-lease --wait queues on one host. Follow-up slice: delete the jobs service, queue scripts and the two CI workflows after checking what hardware/inventory.py, linux_amd.py, model.py and runtime.py import from bigcherry.jobs.

## Objective

Retire the shell queue only after the managed service passes capability-derived real-hardware acceptance and soak. Acceptance is based on current accepted inventory and scientific requirements, never hard-coded GPU slots.

## Implementation status — 2026-09-27

Implemented/offline-tested:

- `tools/bigcherry/jobs/acceptance.py`: deterministic acceptance cases derived from BatchSpecs + accepted inventory; unsupported/missing capabilities remain explicit instead of being dropped.
- `python -m bigcherry jobs acceptance SPEC...`: emits `bigcherry.jobs.acceptance-matrix.v1`, exits 2 until every requested case is supported.
- `tools/bigcherry/jobs/migration.py`: fail-closed converter for the exact historical `run_campaign.sh` wrapper shape.
- `python -m bigcherry jobs migrate-legacy ...`: requires explicit planned N plus original `BC_MODEL`/`BC_HIP_PATH`; legacy GPU ordinal/run-name are metadata only.
- unknown one-off legacy flags refuse conversion rather than becoming arbitrary passthrough arguments.
- permanent tests cover capability support/absence/deduplication, slot-independent migration, unknown-flag refusal and no planned-N inference.
- operational procedures: `docs/reference/jobs/ACCEPTANCE.md` and `MIGRATION.md`.

Still real-host gated:

1. generate the matrix from the actual pending qualification BatchSpecs;
2. complete dev RCD03/RCD11/RCD12 GPU/production/cgroup gates;
3. force the incident/recovery matrix on dev;
4. complete at least one full predeclared series through submit -> execute -> committed harvest -> report with no shell watcher;
5. soak alternate required capability classes;
6. disable then archive old queue/watch/switch entrypoints only after the soak passes.

## Acceptance matrix semantics

A case includes target executor/platform, patch, architecture, model, producer, HIP/toolchain path, GPU count/min-VRAM/peer requirement, production-lane flag and common-patch composition. Device index/BDF/render node is not case identity.

Missing executor inventory, host/platform mismatch, absent architecture, insufficient VRAM, ambiguous homogeneous model selection or unavailable peer cohort yields `supported=false` + reason. Absent hardware is never simulated as accepted.

## Migration rules

For each pending shell-queue item:

- preserve legacy logs read-only;
- translate the human source to a canonical BatchSpec;
- re-resolve current contracts/composition/model/toolchain/hardware;
- declare planned sessions explicitly;
- submit as new managed work with a new idempotency key;
- never import `CAMPAIGN_EXIT=` or old shell logs as a completed service attempt/evidence record.

Unsupported legacy arguments require an explicit domain-model change or manual JobSpec conversion. JobSpec remains free of arbitrary shell passthrough.

## Required dev acceptance

At minimum cover every active architecture/toolchain/model class, single/multi-GPU peer shapes in use, producer/input/corpus variations and production-lane behavior. Force harness retry, submission-intent recovery, client disconnect, hold/release/cancel, branch/scientific drift, hardware drift, dirty harvest destination, controller restart, resource/disk preflight failure and production contamination/window recovery.

Scientific FAIL remains a normal completed experiment. No optional stopping or result-driven retry is introduced.

## Retirement/rollback

Retirement candidates after soak:

```text
tools/lab/plan-qualification/queue.sh
tools/lab/plan-qualification/run_campaign.sh
tools/lab/plan-qualification/make-serial-2.sh
hand-written watcher/switch scripts
```

`summarize.py`/`noise.py` may retire once the RCD08 report path has been compared on real equivalent evidence. Rollback means pause new managed submissions and stop managed scheduler execution before using the direct/manual campaign path; never run two schedulers against the same GPUs.

## Change Log

- 2026-11-20T02:55:11.838066+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria, section:notes

## Reviews

- RV4247
- RV9837
- 2026-12-18T08:51:36.198670+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-19T03:28:52.045038+00:00 (updated-by): Updated: section:notes
- 2026-12-19T03:29:29.594629+00:00 (state-transition): State: pending → deprecated
