---
id: RHP12
order: 5
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-11-01T22:51:55.015234+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P0
work: M
---

# Every stage: per-layout baselines and the no-regression gate (return to a known layout without degradation)

## Description

Owner invariant 2026-11-01: which cards are helpers and where the engine runs are inputs; changing layout re-adjusts automatically, and switching back to a known layout must reproduce its recorded performance. Tuning or features added for a new layout must not degrade existing ones. This item defines the baselines, the gate and the rollback, and every RHP stage must pass it.

## Steps

1. Record the first baseline: flashnext-4gpu on the W4H2 default (#505) - 8-session prefill probe, 6-stream decode (step time from /metrics), 42K probe, KLD.
2. Record flashnext-2xtx (and other declared layouts available) the same way.
3. A bigcherry command that runs the gate set for a layout and compares against its baseline with paired ABBA statistics.
4. Wire it into each RHP stage's validation.

## Detailed Solution & Technical Design

Baselines under the work root (never in git): $BC_WORK_ROOT/baselines/<layout-fingerprint>/<model-build-fingerprint>/{manifest, prefill-8session, decode-6stream, probe-42k, quality, kernel-times}.json; tuned state under $BC_WORK_ROOT/tuning/{topology,calibration,placement}/<key>.json. Reviewed summaries go to docs/evidence/. The baseline key includes the resolved layout, hardware identity, measured link topology, model and weight digest, backend/kernel build digests, driver/ROCm and serving configuration; the topology key and the benchmark cohort key stay separate. Validated baseline and candidate tune are separate records: a candidate is promoted only after correctness, memory, stress and performance gates pass; a validated baseline is never overwritten by a new tune. On regression the candidate policy is disabled and the last validated ownership restored through a new live epoch (no restart). Return to a known layout: rediscover, reconcile devices, reuse matching calibration and placement records after compatibility checks, stage weights through the live path, commit a new epoch, then check the baseline cohort before promoting.

Add a separate qualification cohort for native consolidation and cross-owner designs after existing gates pass. Freeze production 2.4.1 recipe+ABI, model/quant/layout/power/seed/arrival identity, baseline static ownership + native mover; compare no-op hooks, helper-only, shadow, forced then adaptive. Test same-expert bit parity, cross-path logits/KL and routing identity, matched open-loop/replayed arrivals, workload shift, long prefill, decode/verify/mixed, KV pressure, peak pinned RAM and PCIe bytes/token; report latency tails and migration stalls independently. Include TP2 XTX plus R9700 and optional 6900 only if kernel eligible.

RV4931 causal design: scripts/agentreplay.py waits for each reply, appends output, and uses SystemRandom nonce independent of seed. Closed-loop agent workload is secondary user-level evidence, not a matched causal arm. Freeze same-checkpoint prompts/token IDs/transcript/nonce and offered monotonic arrivals; record actual admission, queue, completion, phase/rows/routes/epochs/cache. Offline policy uses identical route traces; GPU arms freeze requests and report changed routing/output separately. ABBA >=4 clean pairs; predeclare exclusions/timeout/metric, report paired variation and inconclusive noise. Separate idle, forced, policy-rate, cold/warmed/retained and contention cohorts; match power, batching, speculation, context, background load. Never average stalls away. Extend existing managed benchmark/records, no second framework.

## Code Samples & Guidance



## Files



## Validation

The gate itself is validated by re-running a baseline layout unchanged (must pass) and with a deliberately worse setting (e.g. the old W4 GEMV) (must fail).

Retain all existing thresholds and failed KL p99 +0.234 vs +0.2, migration p95 +31.1% vs 5% and p50 +3.4% vs 2% as blockers until rerun passes; no feature promotion from card-free or hit-rate evidence.

RUM19 static cutover has its own paired cohort: identical checkpoint/route/phase and eligible same-ISA row, local vs native-helper and qualified legacy W4 reference; compare actual native row, operand/layout, same-ISA exactness, heterogeneous oracle, exactly-once TP contribution, prefill/decode/verify, queue latency, memory/link peaks. Demonstrate shared native kernel improvement in both roles and matched-pin upgrade, no legacy fallback passes. Existing stricter gates unchanged.

RUM19 performance-preservation cohort: retain exact optimised W4H2 + actual GEMV window, winning rows and fused transport as legacy A, not disabled/slow control. Native candidate B same checkpoint/owner map, identical eligible BDF topology, current safe power (XTX shipped efficient unchanged; R9700 no voltage offset per #2071), matched model/TP/spec/batch/cache/offered arrivals. >=4 clean paired ABBA; decode 1/2/4/6 streams, 8-session prefill, 42K and retained sessions, both gate/up/down at actual small/tail/large bands. Report per-row, full compute chain, launch/queue, transport bytes/token, event/release wait, layer critical path, p50/p95/p99 and throughput; separate trace overhead. Native graph fixed overhead measured (idle <=1% median, <=2% p95), unchanged kernels <=2%, prefill chunk <=2%, existing static step thresholds and quality gates; noisy/inconclusive not pass. Deliberately worse control proves sensitivity. IQ8R new capability has no legacy helper comparator; native-local same-checkpoint independent oracle plus matched row/chain replay and per-layout baseline, no old FP8 performance equivalence. Do not ship a slower migration on convenience grounds; fix/retain winning native row or explicit owner decision without calling it parity.

## Effort & Risk



## Standards



## Acceptance Criteria

Baselines exist for every declared layout available on the host; the gate command compares a run against them; every RHP stage cites a passing gate run before merging a default change.

Transferred RHP06/20: preserve stricter idle-framework median <=1% and p95 <=2%, migration median <=2% and p95 <=5% limits, paired 8-session prefill, 6-stream decode and 42K probes, retained-session cohort and resource limits. Distinguish client event gap and engine step time; #1855 ABBA migration p95 +31.1% and p50 +3.4% are FAIL, actual policy-rate untested. Compare real eligible layouts and restore known baseline, record rejected cells; no waiver or new default from stress alone. RHP22 four-GPU numerical FAIL stays failed; require same-ISA identity and heterogeneous quality, warmed frozen map and mid-scoring movements. RHP09 cold/soak gates remain; exact compatible evidence reuse only.

Retain all existing thresholds and failed KL p99 +0.234 vs +0.2, migration p95 +31.1% vs 5% and p50 +3.4% vs 2% as blockers until rerun passes; no feature promotion from card-free or hit-rate evidence.

RV4931 authoritative reconciliation: idle framework median <=1%, p95 <=2%; migration median <=2%, p95 <=5%; prefill chunk <=2%, unchanged kernels <=2%; cache-hit startup <0.5 s; zero stale/missing/duplicate work or budget breach. helper-kld.json increases: mean <=0.02, median <=0.01, p99 <=0.2, p99.9 <=0.5, top1 drop <=1 percentage point, PPL ratio <=0.05 increase. Same checkpoint, preserve stricter same-ISA identity. compare_records spread is diagnostic, not waiver; noisy results INCONCLUSIVE. RHP22 +0.234 KL p99, #1855 +31.1% p95/+3.4% median, RAD46 tail p99.9 FAIL separate. Retain all 8-session prefill, 6-stream decode, 42K, retained-session, >=1000 churn, RHP09 cold/soak gates. Record actual move rate and frozen vs mid-scoring. Unsupported cells BLOCKED, not PASS.

## Notes

Gate (initial proposals, judged against paired variability, ABBA with >=4 clean pairs): median model-step time <=1-2% worse, p95 <=3%, prefill chunk completion <=2%, unchanged kernels <=2%, migration-period p95 <=5% sustained (spikes reported separately), cache-hit start-up <0.5 s, VRAM never above the hard budget, quality within the KLD/top-1 band, zero missing/duplicate/stale-epoch expert work. Step, layer-wait and kernel time are primary; tok/s is not (the engine is not batch-invariant at temperature 0). The 8-session prefill, 6-stream decode and 42K probes are required for any change to placement or its execution path. Plan source: GPT staged plan 2026-11-01.

REVISION 2026-11-02 (GPT configuration assessment, reviewed): (1) Scope of 'return to a known layout': within the same helper set and engine card, a previous expert distribution is restored live through a new placement epoch (RHP11 v23). Returning to a layout with a different helper count, device assignment or engine role is a reconfiguration (restart) until a larger protocol exists; the guarantee there is performance reproducibility of the cached effective configuration against its baseline, not a restart-free change. (2) Baselines need two identity dimensions: the topology/model/build key (which calibration is reusable) and the workload cohort (which baseline is comparable). (3) A retained-session cohort is mandatory alongside fresh-server baselines: run the ~1M-token 8-session fill first, then the prefill probe on new text (not a prefix-cache hit) and 6-stream decode; record retained tokens, host KV usage, n-gram placement, engine KV loan size, engine expert residency, host-streamed expert units, mover host-to-device bytes, free host RAM and per-step latency. Found 2026-11-01/02: on flashnext-4gpu with the defaults, retained sessions halve prefill (3,837 -> 1,948 tok/s) and slow 6-stream decode 46.9 -> 53.0 ms because the KV cache's expert loan collapses; fresh-only baselines missed it. (4) Each probe gets a defined server state (fresh server, or explicit order) - probe order changed results by up to 2x. (5) Resource gate: a configuration must keep the OS/cgroup/pin safety reserve; a run that leaves 0 GiB free RAM fails regardless of speed. Effective configuration manifests (RSC01) are recorded with every baseline.

RV4754: reuse existing baseline/noise evidence and matched candidate records for affected paths under MEN17; unrelated layout-wide tuning after baseline.

2026-11-30 RV4822: absorbs independent RHP06/20 performance and quality acceptance; keep both measured failures, exact limits and retained-session controls. RHP11 owns mechanics, RHP16 actual policy. No default promotion.

RV4919: RHP09 replaces RHP16 as policy owner, retaining all historical tests and thresholds. Independent gate sequence: unchanged baseline and no-op hooks, helper forced churn (with explicit approval), frozen warmed map and actual mid-scoring movement, policy-rate matched A/B, then any new RHP13 cross-owner cohort. Existing p99 KL +0.234 vs +0.2, p95 +31.1% vs 5%, p50 +3.4% vs 2% remain FAIL. No implementation owner may waive them.

RV4925: qualification matrix is per checkpoint/hash and format, not across different quantisations. Qwen35 IQ8R/FP8 smaller-model constrained pools for development, Flash-Next existing qualified controls and outstanding forced churn/latency gates, DeepSeek text-only capacity on admitted roles after RUM17; vision and DSpark separate. Match open-loop arrivals, fixed context/power/seeds, route parity, same-checkpoint logits/KLD, actual rows, bytes/token, peak pinned RAM and VRAM. No compare modified DeepSeek against unmodified checkpoint as equivalence. Missing format or GPU cell is BLOCKED, not PASS. All existing thresholds and hold unchanged.

Owner helper-first: separate static native-helper release cohort from dynamic migration/adaptive cohorts. RUM19/RUM17 must pass applicable static numerical, exact-once, memory and latency gates including W4 regression and affected roles. Live moves off; unresolved RHP22/#1855/RAD46 failures remain blockers for affected dynamic/unsafe cells, never waive static failures. Full moving/soak/adaptive work later; do not require full RHP12 closure for independently qualified static cells.

F5 GPU-free preparation: freeze exact same-checkpoint prompt/token/route/offered-arrival fixture, ABBA ordering, exclusions/noise rules, existing thresholds and measured resource receipt schema; exercise log join, missing/duplicate/stale and budget-negative cases with existing harness. Review actual baseline identity and affected static cells. No new GPU run until offline F1-F4 pass/review; then leased static W4/IQ8R/IQ2 cohorts. Moving/adaptive failures remain later gates.

F0/F5 provenance: REL02 2.4.1 Flash-Next parity used candidate slice d63324372ee4746a3f51c8795350292f and 4gpu stock/policy-off config, not necessarily current 2041.3.0 matched static candidate. Reuse only exact compatible checkpoint/config/build/row/power evidence. Historical 27B quality is not MoE parity; RHP22 four-card quality and #1855 dynamic failures remain. REL02 efficient R9700 -100 mV later caused silent reply deviation; use current qualified stock or verified shipped setting (-75 mV) with recorded receipts. Do not use unsafe power or four-card requirement to recreate baseline. Mark mismatched baseline pending leased same-session A/B after F5, not an offline blocker or PASS.

2026-12-15 superseded: the per-layout baselines and no-regression gate are now Gate E (tools/lab/radiance/gate-e.sh, run on every published release against the stored plans), the per-bump OLD/NEW regression script (bump-sweep, docs/evidence/2026-12-11-bump-sweep-2080.3.1-2090.0.0), the Flash-Next parity script and the evidence rows kept in docs/evidence. RHP stage owners cite those, not this item.

## Change Log

- 2026-11-01T22:51:55.015234+00:00 (created-by): Created by agent

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:54.713409+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-02T00:53:25.263305+00:00 (updated-by): Updated: section:notes
- chg_20261102_005338_planning-one-serve-command_5259
- 2026-11-02T00:54:00.299817+00:00 (updated-by): Updated: section:ledger-events
- chg_20261102_012258_long-running-flash-next-server_6339
- 2026-11-02T01:23:06.428488+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-27T15:14:32.845019+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4822
- 2026-11-30T01:58:07.836793+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:00:39.849070+00:00 (updated-by): Updated: section:notes
- RV4907
- 2026-12-02T00:35:32.687745+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4919
- 2026-12-02T01:04:30.616797+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:11:25.583581+00:00 (updated-by): Updated: section:acceptance_criteria
- RV4925
- 2026-12-02T02:10:32.117894+00:00 (updated-by): Updated: section:notes
- RV4931
- 2026-12-02T02:48:06.169554+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:48:13.910711+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:07:57.444648+00:00 (updated-by): Updated: section:validation
- 2026-12-02T06:01:29.828233+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:23:30.951843+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:49:08.095176+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:24:04.063204+00:00 (updated-by): Updated: section:validation
- 2026-12-15T12:48:41.891764+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:49:21.795877+00:00 (state-transition): State: pending → superseded
