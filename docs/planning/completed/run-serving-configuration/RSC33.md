---
id: RSC33
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-03T00:21:36.678407+00:00'
breadth: ''
skill: ''
created-by: agent
work: S
---

# Remove obsolete automatic host KV pool and concurrency thresholds

## Description

Apply owner revision: size auto from host room and block geometry; retained history is independent of concurrent sessions. Migrate manifest and admission caps, tests and documentation.

## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Fix2 rebuild passed for all serving component targets using nice -n 15 and -j4. All 43 serving CTest tests passed in 150.25 seconds, zero failures, GPU devices excluded. Model-constants and docs-catalog pytest guards: 16 passed. git diff --check and Ledger sync passed without warnings. Both measurement tests cover wire maximum acceptance, maximum+1 named rejection, zero acceptance, and above-concurrency history. Owner explicitly requires no commit/push.

## Effort & Risk



## Standards



## Acceptance Criteria

Preserve auto sizing and above-concurrency history acceptance. Both measurement publishers accept 2^53-1 retained tokens and reject 2^53 with a named error, using the same derived bound as sizing. Ledger minimum comment describes one block. Serving rebuild/tests and both requested guards pass.

## Notes

Owner revision removes the pool-plus-one rule, which had no recorded rationale. Useful cap derives from checkpoint slots times full context for recurrent/window state; pure paged KV has no finite history cap. All sizes also respect host room and exact manifest byte representation. Manifest retention and P1/native measurements no longer clamp or refuse retained history by concurrency. Documentation updated. Scratch report contains command and log references; no GPU performance or hardware validation claimed.

R8 follow-up restores wire uint retention bounds using a shared binary64-derived ceiling, tests max acceptance and max+1 rejection, and corrects the one-block minimum comment. Owner requires no commit or push.

2026-12-03 FOLLOW-UP, OPEN DEFECT in the shipped sizing (#2112, release 2041.11.1). With host-kv-mib: auto on the 27B 2x450K config (host room 152,740 MiB by MemAvailable) the engine resolved a 149 GiB tier, passed Gate E, then stalled in startup for over 12 minutes: the startup thread was running inside libhsa-runtime (pinning the host pool), RSS flat at 169 GB, MemFree about 10 GB. Production was stopped and restarted with an explicit host-kv-mib: 61440 (the size RSC30's full-size evidence showed fits) and became healthy in 50 s. Cause NOT established: it may be the size of a single pinned registration, MemFree versus MemAvailable (the RSC30 full-size evidence already records a 83,968 MiB run in trouble while 61,440 MiB fit and recommends looking at MemFree), or the HSA lock path; none of these is verified. Required next: a card-light probe of pin time versus size (host pool registration only) to derive a pin-capacity bound, then make auto respect it (derived from the probe or the runtime, no hand-picked constant). Until then production sets the tier explicitly.

Host KV expressions follow-up slice: audit sizing constants; implement fixed/auto/<n>x kv/<n>x session and a named system reserve with free-page room bound; CPU serving tests and contract/model/docs guards. No GPU, commit or push per owner. Proposed reserve is 20% of MemTotal, pending owner confirmation. Pin registration timing probe remains separate.

Host KV expression slice implemented: memory.host_kv_mib accepts fixed MiB, auto, decimal x kv/session; old host_kv_policy split removed. serving.toml owns generated host_kv_auto=1.5x kv and proposed host_system_reserve=0.2 (20% MemTotal, pending owner confirmation). Every mode is capped after measured consumers/checkpoints/reserve by MemAvailable, MemFree, cgroups and live driver pin headroom. Positive measuring drafts use staging-only probes, including oversized fixed requests; site caps support expression baselines. Incident geometry resolves auto to 68869 MiB (room 163605 or 152740 MiB), not 149 GiB. Final Debug serving build/tests used nice -n 15 and -j4: all 43 CTest tests passed in 143.41 seconds, including contract guards and expression/fixed/site/room-cap integration. Model-constants and docs-catalog guards: 16 passed. Late engine host-check syntax compilation with warning-as-error and git diff --check passed. Ledger event chg_20261203_021833_host-kv-cache-sizes-can-use-ca_1025 records the change. Owner-requested scratch audit/report retain constant inventory, remaining constraints and a model-free host-registration timing probe design. No GPU, commit or push. Pin-capacity probe/guard and hardware incident validation remain separate; free-page admission is not a registration-latency guarantee.

Independent r10 Part B correction: reject checkpoint products, MiB-to-byte conversions and aggregate consumer accounting overflow by name; use overflow-safe ceiling division. Expression targets now round upward to sufficient whole MiB before fixed room/wire/history caps. Incident auto target becomes 68870 MiB; 2x session stays 43120 MiB. Boundary regressions and CPU serving/guard validation in progress. Owner directs uncommitted changes only, with no push. Historical completed item retained; this note records the follow-up review rather than reopening its historical scope.

r10 Part B final CPU acceptance passed: Debug serving targets rebuilt with nice -n 15 -j4; all 43 CTest tests passed in 143.34 seconds, including host-ledger overflow/rounding and manifest writer conversion regressions plus contract registry/check/identity guards. Model-constants, docs-catalog and tooling-boundary guards: 26 passed. git diff --check passed. Ledger event chg_20261203_024102_host-kv-sizing-refuses-overflo_2997 synced without warning. Sizing audit and report2 refreshed; no GPU execution, commit or push. Proposed reserve and hardware registration latency remain unproven policy/hardware questions.

## Change Log

- 2026-12-03T00:21:36.678407+00:00 (created-by): Created by agent
- 2026-12-03T00:22:38.837381+00:00 (state-transition): State: pending → in_progress
- 2026-12-03T00:29:59.556177+00:00 (updated-by): Updated: section:validation, section:notes
- 2026-12-03T00:30:04.646707+00:00 (state-transition): State: in_progress → completed
- 2026-12-03T00:56:02.923924+00:00 (state-transition): State: completed → in_progress

## Reviews

- RV4943
- 2026-12-03T00:56:42.223881+00:00 (updated-by): Updated: section:notes
- 2026-12-03T01:01:08.818191+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-03T01:01:13.843057+00:00 (state-transition): State: in_progress → completed
- 2026-12-03T01:58:25.447222+00:00 (updated-by): Updated: section:notes
- 2026-12-03T02:04:26.034791+00:00 (updated-by): Updated: section:notes
- 2026-12-03T02:27:51.223932+00:00 (updated-by): Updated: section:notes
- 2026-12-03T02:39:24.874460+00:00 (updated-by): Updated: section:notes
- 2026-12-03T02:44:24.852644+00:00 (updated-by): Updated: section:notes
