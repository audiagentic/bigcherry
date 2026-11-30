# REL02 canonical 2.4.1 build and host gates

Built BigCherry de7ef0c41, upstream fe12b49a610b6b7f57f747a84369441a258fabe3, main ancestor 888ca1e33. Lane radiance:stock:linux-radiance via execute_lane_build, ROCm 7.2.4, GCC 14.2, FFmpeg ON, architecture union gfx1100/gfx1201/gfx1030; eight parallel build jobs. No GPU workload, power change or install.

- Source tree OID b5343e975bc5e47ed50b7f5acc221acb089ba7e3
- Source slice d63324372ee4746a3f51c8795350292f
- Materialisation 891ab4799176f7b47f7391f6dc9405ae
- Build plan 59d589aefa780c39b807a91aaaaae262; build ID 0a7ea684541f7d9b11bc588df0a064f0
- Binary SHA-256 2114c30b043127057bb2aa92f5c47b51c8dedb380c37d9a11a6421b6ac7c43bd
- Runtime bundle hash cdbb90a9d4857310af714b5ddda675c2

First attempt engine target failed (detailed child log truncated by transport; cause unverified). Exact retry with durable process-level log passed, no source changes. All six owned components built; no ngram-helper outputs in runtime. Warnings include HIP occupancy targets and libr2 macro redefinition; not runtime validation. Initial ABI attempt stopped because canonical source directory was absent with its metadata still present; normal materialize_source restored it with identical tree/slice/materialisation/pin. Cause of disappearance unverified. CandidateRuntime.verify then passed actual binary hash and source attestation.

## Validation

| Gate | Observed |
|---|---|
| ComponentGate plugin_abi | 73 DSOs, all expected ABI47 and matching libr4d layout |
| ComponentGate component_tests | 94/94: 5 libr3, 48 moe-remote, 41 serving; zero failures |
| Native explain | 21/21 shipped YAMLs, exact candidate binary and owner, read-only admission |
| CPU smoke | pinned tiny IQ8R model hash f6221c8484f74e0942307b6d2035260200d801ff79610fa8c64618aa1bc0c6a7; three repeatable prompts, no GPU log hits, clean SIGINT exit 0; peak RSS 445988864 bytes |
| Plan memory owned C++ fixture | compiled and executed, pass |
| CandidateRuntime.verify | binary and source attestation pass |

FlashNext full logp.f16 SHA-256 a6e1faf4d7f491edaaebede95b58fed5987802ec31c7e971b011547f420bc2a4 and corpus SHA-256 c335b9a3128dc94947c5d78c6380187431e554ab7462d4c5dcfd6e77641a125b match committed reference provenance. No new reference recording. Model/tokenizer/layout compatibility and native execution receipts remain acceptance prerequisites.

Raw task receipts under work/rel02-canonical-de7ef0c41: outcome.json, retry.log, component-gates.json, component-gates-retry.log, explain/summary.json and cpu-smoke/cpu-smoke.json. Keep exact build and source identities above for reuse; do not substitute a different binary. Canonical lane build and declared component gates pass; separate composition syntax phase, native engine-only linked test fixtures, MEN17 acceptance integration, measured quality/performance, installed Gate E and REL01 carry decision remain outstanding. No release promotion.

Subsequent main reconciliation: 3d5e21e35 (release metadata, documentation, XTX power-profile example 2500 MHz and tests only). No engine/patch/component build inputs changed since de7ef0c41. Reconciled branch power-profile and release-line pytest suite: 36/36 passed. The actual built commit remains de7ef0c41; do not infer a new release artifact from a documentation/config example merge.

## Refreshed helper YAML candidate

Main ff130fceb (platform 2.5.0 and #1964 runtime helper_profile.yaml) reconciled at 9ff66de64. Canonical lane passed with same source slice, pin and toolchain; new plan 28aeaa6e8e845bbf1d1e0c3864be9cc9, engine SHA-256 unchanged. 73 ABI/layout checks, 94 component CTests (5/48/41), 21 native YAML explain and CPU smoke pass on refreshed build.

Separate HIP OFF / FFmpeg OFF / O0 native test build: bc_b16_kv_runtime_test, bc_kv_layout_contract_test, bc_rank_devices_test, bc_shared_slot_test, bc_native_fleet_config_test, bc_native_managed_test. Initial 5/6 due to omitted radtest_over fixture; built that test-only target, reran 6/6. No production change or GPU workload.

MEN17: reuse release runtime_files/digest, seal unstripped payload in LaneBuildOutcome and bump state; require digest before/after acceptance. Missing or changed digest refuses. 243/243 regression tests, five focal tests pass after persistence assertion. Actual refreshed 108-member payload sealed and independently verified after host gates: b2e6904277cc6138c40bbb0b2b183d5da36f75d65e42ba3a89227ecf078844f9. Not an installed archive digest or proof of loaded runtime selection. Native execution receipt integration and measured acceptance remain open. Legacy declarations still refused.

Raw receipts: work/rel02-helper-yaml/{build.log,outcome.json,component-gates.log,json,native-host.log,native-host-retry.log,final-host.log,explain/summary.json,cpu-smoke/cpu-smoke.json,sealed-outcome.json,identity-tests.log}. No new kernel changes.
