---
id: RUM29
order: 0
plan: patching-radiance-upstream
state: completed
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

- [x] Reproduce each concern first; close it if an existing admission or runtime check already catches it
- [x] If real, correct it where that decision is already made (carried helper memory: recheck live room after the helpers are ready, without counting their memory again)
- [x] Extend an existing test only where needed; no new conformance framework or release gate

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

- `engines/radiance/components/serving/session.cpp`
- `engines/radiance/components/serving/session_fake_engine.cpp`
- `engines/radiance/components/serving/session_stored_test.cpp`

## Validation

- Original defect: admission before startup could not detect reduced room caused by the ready helpers. The first regression reproduced engine spawn with an enlarged helper footprint; the initial strict RSS fix was superseded by review.
- The corrected stored replay test starts with unchanged helpers, starts with larger helpers and sufficient reduced live room, and refuses larger helpers with insufficient room after both are ready. The refusal reaps all helpers, spawns no engine and leaves the stored manifest unchanged.
- Built all 44 declared serving component test targets (exit 0).
- Final CTest: ctest --test-dir <serving-build> --output-on-failure -j 4; 44/44 passed, exit 0, 102.69 s. Stored replay passed in 17.88 s.
- Previous release asset tests: 25/25 passed. The protocol checks and release packaging are unchanged by this correction.
- No GPU work, new gate, fingerprint or compatibility path.

## Effort & Risk



## Standards



## Acceptance Criteria

- Each concern is reproduced and fixed, or shown not to occur with the evidence.
- No new framework, gate, version or digest tracking.

## Notes

A third finding, a known_broken disposition excusing any failure, is fixed separately (PR 2253). The review also named plugin-extension opportunities for rad0045 (route replay kernel and op), rad0046 (retained E4M3 rows) and rad0054 (FP8 prefill rows): carry them in the RUM26 extension inventory.

2026-12-11 implementation and review correction: In session.cpp the early recheck_native_host_room() precedes start_helpers() and uses the carried helper resident MiB. The same check now runs after helper readiness and handoff segment verification, before engine launch, with a zero helper term. A strict comparison of the helpers' live RSS to their stored measurement was rejected: normal RSS variation must not prevent reuse of the last good named plan. Admission is determined by whether the engine's measured allocation still fits in the available room, not whether helper RSS grew. A refusal preserves the stored plan.

Accounting: require_measured_host_room() includes the future engine allocations, resident_other_bytes and reserve, plus the helper term only before helper startup. The post-helper check refreshes MemAvailable, cgroup and pin headroom; the ready helpers' pages are already reflected in these live facts. No helper residency is added a second time. The card-free replay fixture increases helper anonymous memory and updates the fake MemAvailable/MemFree at the last helper's readiness; both an adequate-room restart and an inadequate-room refusal are covered. Any later engine-triggered helper allocation remains outside this checkpoint.

Release protocol: verify_serving_build() checks edition 3 on both sides and equality of built/staged bc-serve bytes, so the claim that it checks only the edition is incomplete. The engine entry point uses engine_admission_from_json() with an explicit document kind and strict typed fields; native_config_manifest_test.cpp covers invalid wire/edition and engine-admission refusals, and bc_contract_check checks the generated registry outputs. This protects known structural incompatibilities at runtime; arbitrary same-edition semantic drift remains a review/test responsibility. No extra release gate, version, digest fingerprint or compatibility path was added.

## Change Log

- 2026-12-05T22:44:04.295511+00:00 (created-by): Created by agent
- 2026-12-05T22:44:20.826721+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-05T23:43:16.760189+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria

## Reviews

- RV9831
- 2026-12-11T04:04:08.391193+00:00 (updated-by): Updated: section:steps, section:notes, section:validation, section:files
- 2026-12-11T04:05:27.053275+00:00 (updated-by): Updated: section:validation

## Ledger-events

- chg_20261211_040540_native-serving-now-checks-live_3808
- 2026-12-11T04:05:45.798761+00:00 (updated-by): Updated: section:ledger-events
- 2026-12-11T04:18:48.651214+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-11T04:19:31.223554+00:00 (updated-by): Updated: section:validation
- 2026-12-12T13:43:45.279043+00:00 (state-transition): State: pending → completed
