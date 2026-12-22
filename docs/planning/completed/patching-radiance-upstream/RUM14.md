---
id: RUM14
order: 14
plan: patching-radiance-upstream
state: superseded
created-at: '2026-11-22T08:21:43.996915+00:00'
breadth: ''
skill: advanced
created-by: gpt-6
priority: P1
work: L
---

# Use one production native container-weight materializer for declared-graph tests

## Description

Radiance 2.2 / ABI44 already owns ONE native loader: Engine::load_weights in core/engine_bringup.cpp obtains resident destinations and calls plan_container_weight, RelayoutPool and sweep_container; refill_weights reuses the same path. The LTX02 model-backed C06 test proves all 10 declaration weights per rank, 2 nonidentity IQ8R scale relayouts, and 24 source-backed native hook calls but has not loaded resident weights into RadCtx. This RUM14 owns only a generic reusable production declaration-to-resident-weight seam. LTX02 exclusively owns LTX Attn/Act/Lin issue, numerical oracle, video/audio quality. RUM13 already owns AQL exact collective qualification; RUM06 owns group lifecycle; RUM05 owns admission. No duplicate loader, scheduler, registry, config reader, transport, or reopening completed plans.

## Steps

F2 helper-first on current ABI46/47 pin (historical ABI44/C06 criteria retained). Audit existing native production plan_container_weight, RelayoutPool, sweep_container, weight_share and refill; red test missing selected resident weights. Reuse existing preadmitted Program path if available; otherwise move minimum core-owned planner/pool seam with no copy. Host-only bounded real RAD source payloads and synthetic negative fixtures: full expert vs rank share, all source planes, native selected layout, exact offsets/bytes, shape/scale/stride, missing/truncated source, wrong rank, alias, overflow, stale layout, cancel/partial transfer. Native load/refill and helper call same code, compare original production receipts and native unrelayout/independent source oracle, publish only complete ready destination, release on failure. Host destination and test device backend only; no actual card copy. F2 closes offline gate, not full RUM14. Preserve existing C06 10 weights/rank both 8/8/16 and 12/12/8 maps, two nonidentity IQ8R relayouts and exact output checks, but full LTX issue/GPU quality is separate LTX02 follow-up and not helper prerequisite. Later leased native load/refill/SSD/mixed-GPU serving canary, actual device layout/residency and timing before closure.

## Detailed Solution & Technical Design

The core issue is NOT a missing collective: C05 native RadCtx already passed 2,088,960 exact BF16 comparisons with source gain on three cards and C06 native AQL initialized 108 instances for each reversed card order. The missing ownership boundary is source-model weight residency. In the production core, core/engine_bringup.cpp:3863 plan_container_weight constructs LoadRun and StagedWeight; 3200 RelayoutPool::run invokes weight_planes and the kernel layout (or identity and widen/narrow); 3369 sweep_container reads in file order; 3923 Engine::load_weights owns the placement/mover walk; 4259 Engine::refill_weights reuses the same planner and sweep. Core Engine::start constructs the whole model and cannot take a prebuilt test Program through its public start interface. Prove whether there is another smaller existing entry point before extracting.

Conceptual generic ContainerLoadBatch (name is illustrative, not an API commitment): accept already-validated native Program weights and rank destination pointers, use exactly the production planner and pool, publish only after complete success. Engine remains the sole placement, host memory tier, device code and checkpoint identity authority. Host native tests are bounded consumers of that shared loader, NOT a second file reader or IQ8R layout algorithm. If moving the whole pool would add maintenance paths or duplicate 500+ lines, stop and redesign. No wrapper that simply calls the same callback on test-only gathered plane bytes qualifies. Preserve native ABI and ownership, no per-step lock/allocation. Reuse the frozen current-source patch conventions.

Extend native seam design with future RHP13 selected expert destination use: Engine::load_weights/refill_weights already share plan_container_weight, RelayoutPool, sweep_container, native weight_share and provider layout. Extract only necessary batch selection/destination contract, move/delete duplicate source planning; support complete expert versus rank shards, all planes and exact quant/layout, protected and previously skipped metadata, bounded staging and atomic readiness. Audit worker_container/worker_move_slots/worker_residency for reuse as later consumer; do not assume helper representation matches engine, do not introduce public ABI unless needed. C06 acceptance remains required for full RUM14 closure; GPU-free helper slice F2 can be delivered first.

RV4928 readiness: installed 2.4.1 Residency::init sizes slots from Program weights. No dynamic handle insertion; lookup can fall back to WeightInfo::ptr; skip-owned mapped placeholder is never-readable. First prove all future engine operands are predeclared on all TP ranks and have eligible native slots. Reuse plan_container_weight (engine_bringup.cpp:4457), weight_share, RelayoutPool and sweep_container for selected destination; preflight ranges/layout/size, publish after complete copy. No second writer or forced table on all-VRAM path. RHP13 owns reservation/publication; LTX02 owns C06. IQ8R routed group128 BF16 vs group256 two-level trunk scales require actual tensor declarations.

RUM26 carries the RUM19 requirement for the helper as a required production consumer of the SAME native selected materialiser in F2, after F1 and independently of C06 hardware qualification. Derive full-width helper weights and TP rank shares from native Program/WeightInfo, declared operands and provider layout; no helper reader/layout/upload path copied or retained. Native execution context and provider receipt from RUM26; participant allocators/epoch remain RHP13/RHP11. Prove shared loader and remove duplicate Runner::plan_weight/load code after parity. C06 original gates remain.

## Code Samples & Guidance

RadFile + frozen Program and WeightInfo + validated rank-share + declared destination -> native production plan_container_weight / RelayoutPool / sweep_container -> identity or native IQ8R relayout + upload -> RadCtx. LTX02 owns only next Act/Lin/attn_core issue and TP1 reference. Explicitly forbidden: independent LTX plane reader/rectangle gather, raw copy of nonidentity rad.planes, second transport or per-step loader.

## Files

Frozen Radiance core: core/engine.h, core/engine_bringup.cpp, core/format/radfile.h, core/format/share.h, core/runtime/ctx.h, core/build/rad_build.h. Source-managed BigCherry patches: engines/radiance/patches/, recipes.toml, exact patch-unit tests. Existing LTX C06/C05 consumer: tools/lab/radiance/ltx-tp3/native-c01-gate/ltx_c02_lin_declare_test.cpp, ltx_c05_issued_test.cpp, CMakeLists.txt; existing diagnostic rad0060_ltx2_tp3_linear_declare (unselected, source immutable unless separately justified). Evidence: docs/evidence/2026-11-22-ltx25-ltx02-c06-weight-contract/README.md, docs/evidence/2026-11-22-ltx25-ltx02-issued-aql-rms/README.md, docs/evidence/2026-11-22-rum14-native-container-weight-seam/README.md. Generic RUM14 only; LTX02 is model-specific.

## Validation

Host red/green mutation-sensitive: actual real IQ8R plane byte extents and 24 relayouts/12 rank-modality-split cases, stale layout/missing source/wrong rank/short plane/cancel, no pointer publication on error. Existing native CTests C05 issued QK, C06 native weight-share, C06 host instance rendezvous. Source-pinned patch-rebase-check + component compile + production serving/refill/SSD/host/VRAM regression. For any production loader change a leased installed unchanged-config three-card smoke and both native AQL orders, evidence exact source/build/model hashes and abort behavior. No GPU needed for design-only step, no TP1 or generation claim until actually issued.

Prove original load/refill/C06 exactness and error rollback first; selected subset tests with native complete/sharded expert and nonidentity relayout, compare old helper bytes and capability; retire duplicate helper loader only after all consumers and performance qualify.

RV4928 after C06: selected whole/shard oracle, sentinel and exact native bytes; wrong plane/shape/stride, absent handle, mapped placeholder, insufficient destination, stale epoch, partial/cancelled transfer. Unselected handles and all-VRAM path unchanged. Re-read exact approved 2.4.1 build; prior ABI44 anchors historical, no repin or stale backport. All original C06 and canary gates retained.

F2 depends on stable F1 native Program/handle interface, not full model inference. In F1 prebind bounded synthetic native operands through existing test fixture only; do not create a temporary competing loader. F2 must replace that fixture source staging where applicable with production selected loader and exercise real payloads. Preserve original full C06, refill/SSD, installed canary and ownership criteria for later closure.

## Effort & Risk

P1; medium-high or large, first API/design slice bounded. Main risk: a claimed tiny public helper forks engine_bringup source reading, data layout, cancellation, tier ownership and refill. If no safe shared extraction reducing code/path count is found, STOP with source-proven evidence and change the RUM14 design, not the production ABI. Do not enable LTX TP3 or add a hotpath check.

## Standards

BigCherry docs/reference/agents/WORKFLOW.md and docs/standards/ARCHITECTURE_STANDARDS.md; source-managed patch tests, core/serving component manifest, docs/reference/tooling/TOOL_DISPOSITION.md, evidence/release conventions, no source-file local host paths or hand-picked model constants, native ABI44, exclusive GPU lease. Change Planning/Ledger only with canonical MCP. No shims or duplicate loader.

## Acceptance Criteria

There is a single, engine-owned native production weight-materialization path called by ordinary Engine load/refill and by the bounded C06 declared-Program test; source shares and kernel layouts are native. All 10 C06 weights per rank resident including the two IQ8R nonidentity scales, source extents checked, no partially published output on error, and test-only duplicate read/relayout staging removed. Production refactor demonstrably reduces competing paths and adds no per-step work; current approved-pin component, layout, refill, source-replay and installed canary tests pass; retain historical 2.2 evidence without repinning. LTX02 thereafter proves complete issued self-attention, TP1 parity and fault gates separately. TP3 serving remains refused.

Prove original load/refill/C06 exactness and error rollback first; selected subset tests with native complete/sharded expert and nonidentity relayout, compare old helper bytes and capability; retire duplicate helper loader only after all consumers and performance qualify.

## Notes

2026-11-22 source audit against main 06d5831a0 / bc-radiance 2020.1.1. Existing LTX C05 full three-card Q/K 2,088,960/2,088,960 BF16 exact is seeded activation with real gain, not TP1 captured; C06 host 24 IQ8R relayout hook calls and 4 graph groups / 108 initialized AQL instances per device order, no resident checkpoint C06 or generated video. Scope split: RUM14 generic source loader only; LTX02 (active) model-specific issue/parity; RUM13/RUM06 completed. Details in docs/evidence/2026-11-22-rum14-native-container-weight-seam/README.md.

2026-11-22 after PR #1315 (c72ed6be3): the C06 native test now genuinely ISSUES one checkpoint-weight, single-row block-0 video/audio self-attention in four legal cases, all three ranks, with both mixed AQL card orders passing (108 native instances/order; bitwise equal output across orders). The diagnostic uses bounded test-only c06_gather and direct host/GPU weight pointer/upload staging, not production Engine::load_weights, RelayoutPool or sweep_container. This is a useful LTX02 execution proof, NOT completion of RUM14. RUM14's current generic deliverable is to delete and replace that temporary test-specific weight materialization by reusing one extracted production engine loader; preserve the working issue tests and require net reduction. Avoid implementing an alternate LTX loader or reopening RUM06/RUM13. PR #1316 repairs an actual allocation unwind bug in that diagnostic. No TP1 parity or production TP3 admission is accepted by these results.

2026-11-25 second integration review: docs/design/radiance-integration-review-20261125.md is the exact-source review and controls conflicting earlier wording. Shipping pin remains b6b8751 (2.2.0), upstream observed main 1c104de4 is a development candidate, 119 commits and 327 changed files; no automatic repin or backport. No new compatibility layer, launch manifest, bump driver or identity machinery. Candidate 7244cef0/1c3584a8/5aa5fa0f changes core/engine_bringup.cpp staging completion, host-only bounded reconstruction/refill and failure lifetime. Before extraction re-read approved target native loader and existing APIs, avoid backport/clone stale 2.2.0 sweep code; preserve copy completion and host/refill accounting. Existing native LTX C06 consumer and safety gates unchanged; no dependency on optional provider adoption.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 6 optional video lane, or earlier if generic production correctness requires. Existing C06 issued self-attention but temporary test staging persists; extract single native production load/refill/materialization seam, delete duplicate staging with same failure ownership. Keep LTX numerical/issue gates under LTX02, RUM15 precision independent. No generic new graph/loader.

RV4920: retain C06 as first independent materialisation gate. In canonical 2.4.1 engine_bringup.cpp:4455 plan_container_weight, :4508 load_weights and :4872 refill_weights share native plan; extract selected weight/destination batch only if required. Reuse kernel layout/relayout, source extents, rank shares, staged sweep, no duplicate loader or ABI change just for tests. Later RHP13 whole expert/all-rank shard consumers must prove representation and bounded reserve before reuse; helper path deletion remains RUM16 disposition after parity.

RV4926: exercise selected materialisation with Qwen35 IQ8R rotated code/scale planes and native IQ2_XXS GGML blocks from RUM17 after C06. Reuse plan_container_weight/RelayoutPool/sweep_container and declared native layout; test fused gate/up and down separately, per-rank shares vs complete expert, physical stride, padding, split-block alignment, exact bytes against independent native oracle. Do not expand RUM14 into kernel implementation or introduce alternative quant conversion; unsupported forms refuse before owner selection.

Helper-first scheduling: selected native full expert materialisation is a RUM26 dependency (historical RUM19 H2); reuse C06 tests and generic loader extraction, not entire unrelated LTX media qualification or broad refactor. Keep C06 original acceptance for RUM14 closure; helper slice can be delivered independently with native byte/layout oracle, all planes and rank shares, lifetime and refusal. No parallel reader.

F2 follows F1 native Program/handle proof; supersedes older after-C06 wording as a helper scheduling dependency only. C06 original acceptance remains, no claim host load proves GPU residency. Run host materialisation against bounded real source ranges, never sparse skeleton payload; verify source digest and read extents. Use native device/allocator tests under GPU masks. No new per-step work, shared loader production consumers proven by call-path tests.

F2 managed package handoff: experimental rad0092_selected_load carries the supplied core selected-loader seam, arithmetic/refill guards and host tests; no production membership or patch dependencies. Exact pinned application/idempotence and rewrite composition gates pass on production alone plus F2, and with queued rad0091 plus F2. Seven non-CMake target files are byte-identical to the supplied F2 implementation. Patch/docs pytest: 1618 passed, 63 skipped, 143 subtests passed. Host-only configure passed; requested C++ build/binaries await external measurement lease availability. F1 provider dependency repair remains owned by F1; explicitly build libref/libavx for the combined test run. No C06, GPU, helper-retirement, startup/refill rollback or full RUM14 completion claim. Lead owns commit and shipping.

2026-12-03 F2 status (host level DONE; RUM14 itself stays open). Shipped as experimental patch rad0092_selected_load (#2079), not in the production set. One shared core function execute_container_batch around the existing plan_container_weight, RelayoutPool and sweep, called by Engine::load_weights, Engine::refill_weights and a selected-batch entry; checked arithmetic preflight (including the zero-extent overflow case an independent review found), an explicit refill clip requirement, host tests with real quantised containers written by the production writer and a declared W4 Program receipt, 17 source mutations that must fail at their expected assertions, host call-through of Engine container load, sidecar load and refill. Independent review (Codex read-only) required five changes, all made. PROVED: selected subsets materialise with exact bytes; failure atomicity for valid, exclusive host buffers on ordinary returned errors and cancellation before commit. NOT PROVED: transactional startup and refill (mapped publication and live pointer assignment still precede batch success), cancellation during commit, simultaneous multi-buffer visibility, checkpoint delivery end to end, helper migration to this path, any device behaviour, C06 and LTX02 criteria. The F3 interface questions it leaves (reservation and release ownership, readiness publication, stale-result handling, replacement of live startup and refill destinations, native stream and event completion, Program receipt lifetimes) are answered in the F3 design and carried by RUM19.

F3 integration must extend selected host materialisation into actual native destination/reservation and completion with exact native layout/stride and all declared operand readiness, not the fixed four-plane mask in worker_residency. Staging/commit lifetime and exclusive destination constraints remain; native loader not transactional engine startup/refill. Device tests/rollback required, C06/LTX02 full closure remains independent. No duplicate loader or extra copy without measured proof.

2026-12-06 re-plan: matters for shared helper execution, not only line count. Scope is the native planner, relayout pool and sweep used for helper weights, plus the smallest generic selection or destination boundary for externally owned weights; then remove the helper's own source reading, layout planning and upload orchestration. Historical LTX qualification and fingerprint requirements do not bind this work; they stay with their own plan.

2026-12-15 review. Rewrite: only one deliverable survives, the selected-weight loader the helper will use (host half shipped as experimental rad0092, #2079, not composed); it is a step of RUM26 and has no slice of its own until RUM26 reaches the loader. The C06/LTX acceptance text is historical (LTX TP3 is not enabled) and no longer gates anything; LTX03 to LTX05 own that line if it returns. Priority P2.

2026-12-22 (AEDT): superseded, merged into RUM26.

## Change Log

- 2026-11-22T08:21:43.996915+00:00 (created-by): Created by gpt-6
- 2026-11-22T08:36:23.727103+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4648
- 2026-11-25T02:48:37.694195+00:00 (updated-by): Updated: section:notes
- 2026-11-25T18:52:48.071581+00:00 (updated-by): Updated: section:notes
- RV4909
- 2026-12-02T00:36:06.355770+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4920
- 2026-12-02T01:04:38.054830+00:00 (updated-by): Updated: section:notes
- RV4926
- 2026-12-02T02:10:40.336677+00:00 (updated-by): Updated: section:notes
- RV4928
- 2026-12-02T02:47:25.897710+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:47:34.003223+00:00 (updated-by): Updated: section:validation
- 2026-12-02T05:07:42.136010+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:01:14.161955+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:22:50.510804+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:22:58.395620+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:32:16.555966+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:32:29.237677+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:32:42.348209+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T06:48:51.308846+00:00 (updated-by): Updated: section:validation
- 2026-12-02T13:02:49.860810+00:00 (updated-by): Updated: section:notes
- 2026-12-02T20:56:02.077496+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:25:14.713757+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:43:26.905772+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:46:25.945706+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:02.749789+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:32:08.435991+00:00 (state-transition): State: pending → superseded
