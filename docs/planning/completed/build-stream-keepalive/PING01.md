---
id: PING01
order: 0
plan: build-stream-keepalive
state: completed
created-at: '2026-12-03T04:20:31.301697+00:00'
breadth: ''
skill: ''
created-by: agent
work: M
---

# Admitted stream prefill keepalives

## Description

Implement and correct an experimental managed keepalive patch for admitted requests on Open-model engines, within the requested CPU-only slices. No commit/push, GPU or production access.

## Steps

1. Full brief, native finding and policy read; production native path traced.
2. rad0095 package, setting propagation, native owner capability admission and recipe implemented.
3. Host fake/socket protocol/refusal/disconnect checks, package drift/replay, composition and host syntax checks completed.
4. Evidence report saved after each step; ledger event recorded. No commit/push.

## Detailed Solution & Technical Design

scheduler.keepalive flows FleetConfig -> model Config -> Engine -> ServerOptions using the single native default. submit_all precedes streaming 200. Anthropic message_start follows admission, then named pings; OpenAI initial/periodic comments. Pings stop only when a nonempty content frame is constructed after stop-prefix/JSON buffering, including echo. Native Front::forward_waiting for non-Open models is untouched and outside scope. Atomic per-shape ping/wait counters, lifetime maximum local emission gap, aggregate /stats and one sanitized completion/abort diagnostic observe attempted handoffs, not socket delivery. /stats belongs to dashboard.cpp in the pinned source.

Waited-request counters and diagnostic eligibility now depend on an actually handed-off timed pre-content keepalive, excluding the immediate OpenAI first-byte comment; pings_total still includes all handed-off comments/pings. One-way first-content flag guards frame search after content. Indeterminate transport termination uses incomplete_stream; explicit known reasons remain.

## Code Samples & Guidance



## Files

engines/radiance/patches/rad0095_stream_keepalive/
engines/radiance/recipes.toml
engines/radiance/components/serving/native_fleet_config.cpp
engines/radiance/components/serving/native_fleet_config_test.cpp
tools/tests/patch/test_rad0095_stream_keepalive.py

## Validation

Final correction slice PASS: 236 checks / 11 new host cases; 1730 checks / 81 selected existing fake-server cases; 13 package/convention tests; canonical catalogue generation and --check; patch lint (no rad0095 warnings); all 42 selected patches compose, with 13 rad0095 targets; 30 edits replay already-applied byte-identically; five composed host syntax units (engine/server/front/metrics/dashboard). The Open-Front route passes with no Front patch. Tests cover concurrent counters/units/no early-refusal counts, stop-prefix and Unicode-escape holdback, echo and throwing provider. The inherited transport returns normal chunked HTTP 200 with preceding ping only, no error/message_stop, and success close callback after unexpected throw. No full managed build, correctly linked real SchedulerBridge, native-config full-suite, real model/GPU, client/proxy or promotion qualification claim.

Additional repository-wide quick check: 3 passed / 1 failed. tooling-hygiene reports five existing findings in untouched cli/power_cmds.py, hardware/power_transaction.py and release/pin_bump.py (fixed parent depths and output defaults); git diff confirms no task changes in these files. Both engine catalogues and lab-worktrees pass. This is not a clean repository-wide gate or merge-ready qualification.

Third correction pass: 266 checks / 13 host cases PASS, including ready token before first OpenAI provider call (one immediate comment, zero waited requests and no keepalive diagnostic) and delayed OpenAI content (three comments, one waited request, one diagnostic). Selected existing fake-server suite 1730 checks / 81 cases PASS. 13 patch tests PASS. Catalogue generation then --check PASS with matching ENHANCEMENTS. Lint passed (no problems or rad0095 warnings; unrelated warnings retained). 42-patch composition PASS; 30 edits / 13 targets byte-identical already-applied replay PASS; five composed host syntax units PASS. Logs/recipes in user-specified codex-ping3 scratch. No full managed/GPU build or model/client/proxy qualification.

## Effort & Risk

Experimental, host-tested, not qualified. Non-Open Front status/order/buffering issues are inherited and outside this patch. Full native build, client/proxy and production model qualification remain outstanding.

## Standards



## Acceptance Criteria

Met for the bounded experimental CPU-only correction: canonical honest SUMMARY/catalogue; Open-model-only patch with native non-Open Front untouched; low-cardinality telemetry and sanitized completion diagnostic; visible-frame stop condition including echo and buffered output; observed/documented inherited provider-exception semantics; passing scoped host, fake-server, package, lint, composition and host syntax checks. Production promotion remains outside this completion and requires full applicable qualification and accepted independent review.

Third-pass bounded acceptance met: waited_requests counts only requests with a handed-off timed pre-content keepalive; initial comments still count as pings, without enabling completion diagnostics. Ready-token and genuinely delayed OpenAI regressions pass. Indeterminate close uses neutral incomplete_stream. First-content flag stops frame scans. Independent review findings incorporated; this is not independent promotion acceptance.

## Notes

Task report and all exact commands/logs retained in the scratch directory specified by the stream-ping brief (report.md, host-exact2.log, existing-exact.log, patch-all-final.log, final-syntax.log, component-smoke.log and failure diagnostics). Ledger event chg_20261203_044544_add-experimental-streaming-kee_5795. RV4948 is a self-review of scope/evidence, not independent promotion approval. No commit/push per explicit task instruction.

Task report and exact commands/logs remain in the scratch directory specified by the stream-ping brief. Final host log: host-front-final.log (168 checks / 7 cases); existing-exact.log (1730 / 81); patch-front-final.log (13 tests); final-syntax.log; component-smoke.log. Earlier bypass-Front inference was corrected by actual entrypoint tracing, documented in RV4948 and the report. Current route: session.cpp --config/--bc-admission-fd -> main run_config -> fleet::run -> Front -> open-model Server. Experimental only; no commit/push or production execution. RV4948 is not independent promotion approval.

Correction scope: only the admitted Open-model engine queue/prefill path. Removed stream-keepalive-14; native Front::forward_waiting for non-Open models remains entirely untouched, with inherited early-200/loading semantics outside this experiment. The Open Front forwarding regression remains required.

Correction evidence retained in the user-specified codex-ping2 scratch: report.md saved after each numbered step, host-final.log (236/11), existing-final.log (1730/81), patch-final.log (13), lint-final.json, docs-final.log, compose-final.log, replay-final.log (30 edits/13 targets), syntax-final.log; exact build and validation recipes alongside logs. RV4949 tracks incorporation of the supplied independent review; it is not a new independent promotion approval. Inherited non-Open Front semantics and unexpected provider truncation are explicitly excluded/documented. No commit/push per user instruction.

Third pass incorporates the independent ping2 required P2 and both P3 findings; RV4950 tracks this correction. Report saved after each step in user-specified codex-ping3 scratch. No GPU, production server, commit or push.

## Change Log

- 2026-12-03T04:20:31.301697+00:00 (created-by): Created by agent
- 2026-12-03T04:21:17.711363+00:00 (state-transition): State: pending → in_progress
- 2026-12-03T04:24:45.268532+00:00 (updated-by): Updated: section:steps, section:detailed_solution

## Reviews

- RV4948
- 2026-12-03T04:46:23.480387+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-03T04:46:55.811612+00:00 (state-transition): State: in_progress → completed
- 2026-12-03T04:50:43.807311+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-03T05:11:18.903882+00:00 (state-transition): State: completed → in_progress
- RV4949
- 2026-12-03T05:12:05.143917+00:00 (updated-by): Updated: section:effort_risk, section:notes
- 2026-12-03T05:20:36.453135+00:00 (updated-by): Updated: section:description, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes
- 2026-12-03T05:21:21.949650+00:00 (updated-by): Updated: section:validation
- 2026-12-03T05:21:52.463567+00:00 (state-transition): State: in_progress → completed
- 2026-12-03T05:41:09.444552+00:00 (state-transition): State: completed → in_progress
- RV4950
- 2026-12-03T05:43:26.772785+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-12-03T05:43:54.742101+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-03T05:44:28.070157+00:00 (state-transition): State: in_progress → completed
