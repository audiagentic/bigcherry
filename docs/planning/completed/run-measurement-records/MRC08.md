---
id: MRC08
order: 0
plan: run-measurement-records
state: completed
created-at: '2026-11-27T08:36:23.897113+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
---

# Publish portable benchmark summaries from explicit runs

## Description

Reuse native startup evidence for explicit streaming benchmarks and export a portable Git summary automatically when configured.

## Steps

Capture the resolved startup settings once. Publish the full benchmark locally via the existing store. Generate a versioned allowlisted summary into a configured checkout, atomically and idempotently. Keep the existing PR workflow for commits and pushes.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Exercise repeat export, concurrent export, dirty checkout, failed benchmark, interrupted serving session, and host-specific sentinel values in local evidence.

## Effort & Risk



## Standards



## Acceptance Criteria

Normal serving creates only local startup evidence. Explicit benchmarks retain full local details. Configured export writes deterministic portable summaries and never emits local paths, URLs, device identifiers, or raw text.

## Notes

Draft adds opt-in --record and --export-dir, with a local record written before export and a no-replace file publish. The existing serving manifest supplies KV dtype and context. Depth matrix, warm-cache trials, expanded startup settings, export retry from a stored record and end-to-end validation remain open.

2026-11-27: actual BC 2020.23.2 release baseline: 18 TP2 rounds passed at 512/4096 tokens, 1/2/4 streams, plus real TP3 run-store publication and portable export. Fix verifies tag-bound shipped binary rather than pre-strip metadata; 32 targeted tests passed. See docs/evidence/MRC08-baseline-20261127/summary.json. TP2 raw evidence is not a sealed run record. TP3 validity remains unverified; full content model/drafter identity, matched cohort key, repeat samples, export retry and candidate acceptance integration remain required before closure.

RV4754: committed capture/export changes merged into bump and combined tests passed. Baseline must consume exact candidate and independent old runtime, matching cohort and quality; unverified data stays unverified. General export retry, depth and warm matrices after baseline.

MEN17 matched native candidate record attempt identified canonical source metadata lacks source_commit (only source_slice_id), causing run-record validation failure. Reuse worker materialization attestation and actual source verification when publishing candidate record; retain source sidecar as evidence, installed identity continues tag-bound. Legacy lab slice-only records stay unverified. 50 targeted tests passed.

2026-12-22 (AEDT) review clean-up; open work carried from closed reviews RV4752 and RV4702.
On main: export writes a local run record before the export, rechecks the serving session, emits only allow-listed fields, publishes without replacing, and its identity block carries source commit, source slice, build plan, binary hash, runtime bundle hash and model table identity (tools/bigcherry/bench/stream_bench.py, _publish_benchmark and _export_summary).
Still open: (1) no test under tools/tests calls _export_summary or --export-dir, so the privacy cases in Validation are unproved; (2) the kv_cache_dtype allow-list omits "i8", which shipped configs use, so it is silently dropped from the export; (3) matched comparisons still lack hardware class, effective profile or cohort and drafter identity.

2026-12-22 (AEDT) rechecked on main; left open, reported to the lead. Still true: tools/bigcherry/bench/stream_bench.py:465-468 exports kv_cache_dtype only for a list without "i8", so shipped i8 configs lose it silently; and nothing under tools/tests calls _export_summary or --export-dir.

2026-12-22 (AEDT) both gaps fixed; acceptance met.
- kv_cache_dtype is exported by shape ([a-z0-9_]{1,16}); a malformed dtype, context size, build ID or identity hash now raises StreamBenchError (build ID and hashes were silently nulled before). Values from real 2110.11.0 manifests pass.
- Normal serving: --export-dir exists only on the explicit stream-bench command.
- Explicit benchmarks: the local run record keeps the full workload config and report.
- tools/tests/bench/test_stream_bench_export.py: repeat and concurrent export, a checkout with other files, a failed benchmark, a changed serving session, host path, URL, machine name and prompt sentinels.
Outside the acceptance criteria and not done: hardware class, effective profile or cohort and drafter identity for matched comparisons; depth and warm-cache matrices (noted on ENG18).

## Change Log

- 2026-11-27T08:36:23.897113+00:00 (created-by): Created by agent

## Reviews

- RV4752
- 2026-11-27T08:40:12.305943+00:00 (updated-by): Updated: section:notes
- 2026-11-27T09:39:36.725327+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:14:05.801833+00:00 (updated-by): Updated: section:notes
- 2026-11-27T20:14:39.641368+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:27:49.684067+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:07:06.681211+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:21:45.178821+00:00 (updated-by): Updated: section:notes
- 2026-12-22T00:21:56.191077+00:00 (state-transition): State: pending → completed
