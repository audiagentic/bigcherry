---
id: RCS12
order: 0
plan: build-radiance-components
state: pending
created-at: '2026-11-04T08:38:41.932631+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Model-constant execution guard test and the audit's execution-path fixes (staging planes, GEMV K bound, top-k, histogram, layout resolver)

## Description

Owner requirement: BigCherry must not hardcode model-based implementation into the core; Qwen3.8 Flash-Next (MoE) and Qwen3.8-27B (dense) are both live targets, and a new model must be addable by data (container, manifest, layout) not by editing core code. A read-only audit on 2026-11-04 (55 classified findings, each with file:line and a quoted source line) found that the requirement is not yet met. The helper derives shape from the container (Container::open, segment_shape, layout_for), but several live consumers still use Flash-Next constants for byte offsets, route capacity, heat accounting and matrix math, and the bc-serve layout resolver only knows the single-card Flash-Next recipes. This item owns the fixes ranked P0/P1 by the audit plus the guard test that stops new model literals entering execution paths. It sits beside RCS09 (shape negotiation, per-kernel limits) and RCS10 (generic-model coverage) and does not replace them: each fix lands in the slice that already owns it, and this item is the umbrella plus the guard.

## Steps

1. Guard test first (card-free, CPU CI): model_constant_execution_guard with two checks. STATIC: scan engines/radiance/components/**, patch payloads, tools/lab/radiance launch scripts, engine_adapters and the layout CLI for model-shaped literals (2560, 640, 384, 512, 10, 49, 160 and the n-gram sizes), byte-offset multiplications, kernel dispatch predicates on fixed shapes, std::getenv("R3_*") reads and hard-coded .rad or heat paths; an allowlist entry per accepted use as path:anchor:category:reason:owner:expiry; only bounded capacities that fail closed (kMaxLayers, kMaxTopK, hardware tile sizes, checked K bounds), isolated test/replay files and comments may stay long-term; an unexpired execution-path or configuration-debt entry may not outlive its owning change. DYNAMIC: instantiate Container/fake geometry and layout_for for Flash-Next {hidden 2560, top_k 10, experts 512, intermediate 640, layers 49} plus two synthetic shapes ({2048, 4, 256, 768, 32} and {2560, 16, 1024, 3072, 64}) and assert non-overlapping in-bounds activation planes, max_rows*top_k capacity, histogram coverage, consistent encoder/decoder fields and fail-closed refusal of unsupported kernel dispatch.
2. Fix P0 MC-001..003: remove fixed kActivationBf16Bytes/kActivationQBytes plane-address math from the engine mailbox ops and the helper (moe_mailbox_ops.hip, moe_remote_gpu.h); derive offsets from the segment layout; test with different hidden widths on both sides, mutation-checked.
3. Fix P0 MC-004..005: stop the GEMV silently returning early for K > 2560 (moe_lane_gemm.h, moe_remote_gpu.h): choose the kernel from the true K or fall back to the verified GEMM; startup must also check the full-width intermediate K.
4. Fix P0 MC-016..019 (with RSC05/RSC08): replace the Flash-Next-only recipe_for, fixed GPU selection, TP=1 and plugin list in serving.cpp with validated layout and arch data; cover dense qwen27b-2xtx and an invented third layout in card-free tests.
5. Fix P1: MC-010..011 (no top_k=10 default when metadata is absent: resolve and reject ambiguity before allocating the segment); MC-008..009 (the histogram counts all runtime expert IDs, bounded/chunked scratch, shape-aware heat-file provenance, with RHP02); MC-006..007 (replace kMaxRoutes = kMaxRows*10 with rows*actual_top_k plus slot capacity, including CPU and replay variants); MC-012..014 (one activation-quantisation group and one CPU/GPU TP slice policy from LayoutShape, guarding unsupported formats and splits).
6. P1/P2 follow-ups through their owning items: typed-manifest startup end to end with no R3_* fallback (RSC02/RSC06/RSC08, MC-022..039), placement cost from actual top-k and calibrated policy (RSC03, MC-015/024/025), n-gram width/vocab registry constraints and the TP all-reduce cutover as calibrated arch/layout policy (RCS10/RAD19, MC-020/021/040).
7. Each fix removes or expires its allowlist entry in the same change; no compatibility path stays.

## Detailed Solution & Technical Design

Classification used by the audit: A bounded capacity that validates the real shape and refuses; B diagnostic or test-only; C a model-specific value that affects an execution, selection or planning branch (a defect for any other shape, not necessarily for today's two models); D configuration that belongs in the manifest/layout/arch data; E naming or comment only. Numbers 512, 128 and 256 are often MXFP4 tile, FP8 group or attention warp sizes, not model dimensions: do not replace them mechanically; examine the dataflow and the checked dispatch. Where shape comes from today: Container::open reads layers/experts (max directory IDs), hidden and intermediate (down-projection shape) and top_k from metadata n_expert_used (0 means absent, not 10); segment_shape builds LayoutShape and layout_for derives route, activation, result, map and bitmap bytes with checked arithmetic; Runner::set_shape stores the runtime shape; the engine patch rad0002 declares mailbox ops with the engine's n_embd and top_k. What the audit found outside that path: staging Q and scale planes still offset by 2560-wide constants in producer and helper (MC-001..003); GEMV kernels return early for K > 2560 after the dispatcher chose them by row count only (MC-004..005); top_k fallback 10 and kMaxRoutes derived from 10 (MC-006..011); a fixed 512-expert engine histogram and 128-group activation assumption (MC-008..009, 012); CPU helper reference split 384+256 for width 640 without the refusal the GPU path has (MC-013..014); serving.cpp layout names, device types, rank count and plugin list fixed for Flash-Next (MC-016..019); n-gram kernel registration requires an exact embedding width and vocabulary (MC-020..021). Qwen3.8-27B (dense, no remote experts) is not exposed to the MoE/helper defects; it is exposed to the bc-serve layout resolver blocker and to the tuned TP all-reduce cutover (a policy value, MC-040), and the dense qwen27b-2xtx layout is the first non-Flash-Next layout the guard must pass.

## Code Samples & Guidance



## Files

engines/radiance/components/moe-remote/{moe_mailbox_ops.hip,moe_remote_gpu.h,moe_lane_gemm.h,worker_shape.h,moe_remote_shm.h,worker_hostref.h,moe_remote_hook.cpp}, engines/radiance/components/serving/{serving.cpp,experts.h}, engines/radiance/components/ngram-helper/r3_ngram_host.cpp, engines/radiance/patches/rad0002_moe_remote_handoff/, tools/lab/radiance/launch-flashnext-best.sh, tools/tests/ (the new guard test and its allowlist), component.toml test declarations and tools/tests/release/test_bump_gates.py.

## Validation

The guard test runs in CPU-only CI and is required by patch promotion; it fails when a model-shaped literal is added to an execution path without an allowlist entry, and when an allowlist entry no longer matches the source. The dynamic check passes for all three geometries after the fixes. Mutation-check each fix (restore the constant and show the test fails). Hardware: Flash-Next production layout unchanged in decode ms/step and KLD (the fixes are behaviour-neutral for 2560/640/512/10), checked with the standard A/B; qwen27b-2xtx unchanged.

## Effort & Risk

Large. Risk: the P0 fixes touch the engine/helper shared-memory contract, where an offset mistake corrupts silently, so each change needs both-sides layout tests and a hardware KLD and speed check; changing kernel dispatch by true K must not slow the Flash-Next decode path (gate on the same A/B as every RHP slice). The guard test needs a careful allowlist or it becomes noise: allowlist by anchor and reason, not by line number.

## Standards

No hand-picked constants (derive from the container, layout and runtime); no compatibility shims or default-preserving parameters; fail closed; engine changes only as managed patches with thin calls; GEMM and kernel rewrites only as managed patches or bigcherry components; each fix migrates every caller in the same change.

## Acceptance Criteria

1. model_constant_execution_guard exists, is required in CI, and has an allowlist with owner and expiry on every entry. 2. No unexpired C-class entry remains for MC-001..014 and MC-016..019; their fixes are merged with mutation-checked tests. 3. bc-serve resolves qwen27b-2xtx and an invented third layout from data. 4. A synthetic model geometry different from Flash-Next passes the dynamic layout and capacity checks. 5. Flash-Next and 27B production numbers unchanged.

**Transferred RCS09 acceptance (independent gate):** RCS12 model-shape/generalisation gate inherited from RCS09: enumerate every hidden 2560/top-k10/experts512/layers128/ranks2/activation-group/weight-format/table-size/quant-layout assumption in libr3, moe-remote, bc-gfx12, rad0002/rad0004, serving profile and manifest; classify true container shape, checked representation bound or tunable policy. Shape/quant/layout must come from typed current container/runtime manifest and be validated identically at engine/helper attach; use checked derived buffer capacities and explicit fail-closed variant/limit selection, not fixed Flash-Next success values, model-named forks or unguarded literals. Keep tuning lane/row/GEMV crossover/ownership budget separate in the current native serving profile/calibration authority (do not restore old src/profile/*.ini if retired), with unknown-key/type/range tests. Mutation-check static and dynamic guard over Flash-Next plus two independent synthetic geometry models; different hidden/expert/top-k shape must pass host-replay CPU oracle or refuse with precise reason, and documentation must identify the real onboarding steps. The historical RCS09 v14 header design is evidence, not permission to add a second v14 runtime header or duplicate patch. RCS12's MC-001..019 checks and existing partial/failure gates remain pending until proved.

**Transferred RCS13 acceptance (independent gate):** RCS12 C02 GEMV bound gate inherited from RCS13: replace fixed kGemvMaxK/2560 LDS arrays and silent early-return in moe-remote and bc-gfx12 with checked variant-specific required_lds_bytes and pre-launch choose_gemv(K/group/actual arch capability) that returns eligible GEMV with allocated LDS, grouped-GEMM fallback or a typed refusal before output is reported. Guard must reject stale output and oversized unsupported K; test pure-host 2560 and >2560, topology/group/overflow and selected variants, and register CMake/component tests; retire RCS12 guard allowances only after code tests prove all C02 cases. On gfx1201, gfx1100 and gfx1030 qualify K=2560 byte-identical output and independently measured decode/no-regression (not transferred between architectures); run a real >2560 intermediate shape showing valid grouped GEMM or a clear startup refusal, with no no-op success. Preserve RCS13's cross-file/ABI dependency ordering with RCS14 topology work, and keep RCS14's separate v26 protocol and helper topology owner. No extra GEMV dispatch/selector or model-specific literal allowed.

2026-11-30 Transferred RAD19: audit live helper slice selection against pinned engine/container metadata, not historical TP2 assumptions. Derive split/width/dtype and remove remaining model-shaped selection constants (640/384/w4nl64a8h) where reached; refuse unsupported geometry with actual reason, never revive obsolete slice mode merely for a test. Verify current fallback kDtype in moe_remote_gpu.h, kExpertWidth in moe_lane_common.h; bit-identical Flash-Next slice replay and second model where admitted, synthetic alternate shapes and r3_moe_shm/backend tests; explicit no-reach/refusal and guard ownership for dead paths.

## Notes

Source: model-constants audit 2026-11-04 (55 findings; report and findings.json kept in the work root, not in git). Plan ownership per the audit: RCS09 shape negotiation and per-kernel limits, RCS10 generic-model coverage, RSC05 layout and device resolution, RSC06 typed helper loader, RSC07 engine loader, RSC08 unified manifest and launch cutover, RSC03 calibrated resource plan, RAD19 performance experiments. These are assignments, not completed items.

2026-11-04: step 1 STATIC half done. tools/bigcherry/model_constants.py scans engines/radiance/components, patch payloads and tools/lab/radiance for model-shaped literals (2560, 640, 384, 160, 49, .rad paths) and the symbols the audit found them behind (kActivationBf16Bytes, kActivationQBytes, kLegacyIntermediate, kExpertWidth, kRankWidth, kHidden, kMaxRoutes); engines/radiance/model_constant_guard.toml classifies the 99 current hits (94 entries, A/B/C/D/E). C and D entries name an OPEN plan item as owner and become invalid when it completes, so fixing a finding means deleting its entry in the same change. tools/tests/core/test_model_constants.py runs it on the real tree and mutation-checks the checker on a synthetic tree. NOT done: the DYNAMIC half (Container/fake geometry and layout_for at Flash-Next plus two synthetic shapes, a C++ card-free test), the getenv(R3_*) and numeric 512/10 scans (declared settings are audited by the component gate; the bare numbers are too ambiguous to scan without dataflow), and steps 2-7 (the fixes).

CONSOLIDATION 2026-11-22 NATIVE-OWNERS: receiving RCS09,RCS13 These are uncompleted acceptance requirements, not new release/quality passes. Historical source plans remain available as superseded records. Keep legacy and blocked/no-route behavior fail closed; do not add parallel native control planes or tools.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 1 priority. Re-audit remaining C-class allowances by actual call path. v26 topology already exists; moe_lane_common.h kExpertWidth/kGateUpWidth have no other component references and old moe_remote_shm.h zero-arg byte-size helpers have no other component references; distinguish dead definitions/test fixtures from live consumers before rewriting. Use existing container/worker_bootstrap/v26 shape/worker_footprint/gemv_geometry and GPU-contract tests; prove two non-Flash-Next synthetic geometries and checked invalid counts/format paths only where coverage missing. No v27 or duplicate schema; remove/reclassify actual guard entries with source proof. Preserve actual native production helper cases; RAD19/RAD23 only remaining real capabilities.

2026-11-26 roadmap reconciliation at 165d6f724: Absorb residual RCS14 topology acceptance, not another v26 migration: preserve card-free topology/invalid count/overflow/offset/old version/ACK/plane isolation/exactly-once and non-Flash-Next geometry; verify no topology constants remain beyond typed representation/protocol limits; reuse existing v26 tests and proof. Preserve RCS14 independent representative TP1 two-helper and TP2 one-helper output/speed/KLD acceptance (existing matched evidence if applicable), actual TP3+remote only if enough physically separate cards; unsupported combinations refuse. RAD23 owns actual remaining supported role combinations, not hypothetical capacity. RCS14 historical Gates A–F retained. Also own VTP34 audit C01/C02/C10 model-derived shape, GEMV and heat, C18 shared model ownership/geometry and C20 dormant ngram model constants (if disabled, explicitly document scope/refusal, no new GPU ngram support); check C04/07/12/23/24 already-fixed against native cutover only when affected. VTP34 acceptance of data-only new model/topology preserved here and RSC11; archived audit remains source.

2026-11-30 owner-approved controlling format scope: Model-constant audit must not require positive qualification of retired Qwen block-FP8/MXFP4 trunks. Preserve generic shape checks, actual live execution guards and unsupported-format refusal; do not change true representation bounds for retained plain MXFP4 drafter or E4M3 storage/KV. MEN24/RCS27 own retirement and selected provider coverage.

2026-11-30 dependency reconciliation (RV4791): RHP01 now owns all surviving RHP08 coverage; no deprecated RHP02 transport/cutover prerequisite. Existing model-derived guard and v26 acceptance unchanged.

RUM19 extends existing guard to forbid new custom helper expert format switches, activation/layout/load/dispatch duplication or fixed model/plane/FP8 assumptions; guard actual native row/provider declaration and role capability instead. Existing guard and all model-constant findings remain. No duplicated parser or standalone registry.

2026-12-18: owns the category D exception for the hard-coded model container path in tools/lab/radiance/rad32-perf.sh (engines/radiance/model_constant_guard.toml), moved from MEN14 when #3172 deferred MEN14 (#3173). Remove it by reading the model from native model/layout identity, or prove the wrapper is retired; never downgrade or waive the entry.

2026-12-22 (AEDT): the 2026-11-12 generic-configuration audit (findings C01-C24, plan P0-P4) moved from the dense 27B plan folder to docs/archive/planning/generic-configuration-audit-20261112.md. Its status table was not re-verified; model constants it lists that are still in code belong to this item's allow-list.

## Execution staging (2026-11-13)

Historical 2026-11-13 order superseded by delivered v26 and RHP02 deprecation. Current order (2026-11-30): retain remaining RCS13 GEMV and RCS14 topology acceptance already transferred into RCS12; reuse existing card-free tests and representative affected hardware parity. RHP01 independently owns engine routing coverage and admitted-pass tail/MTP parity (including former RHP08); reuse rad0010 diagnostics and actual helper histogram without creating a new observer or replacing the live source. RHP16 owns policy eligibility. Do not schedule abandoned RHP02 slices A-D. Keep actual shared protocol/geometry dependencies and standard affected-path decode/prefill and KLD gates; no new v27 or duplicate collection.

## Change Log

- 2026-11-04T08:38:41.932631+00:00 (created-by): Created by agent
- 2026-11-04T08:39:20.421299+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261104_083930_a-plan-item-now-tracks-making_2415
- 2026-11-04T08:39:34.906520+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T22:37:02.085119+00:00 (updated-by): Updated: section:notes
- chg_20261104_223702_a-new-test-blocks-model-specif_4673
- 2026-11-04T22:37:06.168768+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-13T03:54:41.818055+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4511
- 2026-11-22T10:35:34.331357+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- RV4514
- 2026-11-22T10:47:24.514458+00:00 (updated-by): Updated: section:execution_staging_2026_11_13
- RV4519
- RV4677
- 2026-11-25T18:50:05.922467+00:00 (updated-by): Updated: section:notes
- 2026-11-25T19:01:49.205335+00:00 (updated-by): Updated: section:notes
- 2026-11-25T22:05:22.837890+00:00 (updated-by): Updated: section:execution_staging_2026_11_13
- RV4786
- 2026-11-30T00:20:14.312817+00:00 (updated-by): Updated: section:notes
- RV4791
- 2026-11-30T00:44:12.371505+00:00 (updated-by): Updated: section:execution_staging_2026_11_13, section:notes
- 2026-11-30T04:13:15.773300+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:08:28.331852+00:00 (updated-by): Updated: section:notes
- 2026-12-18T12:14:20.950709+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:35:37.194478+00:00 (updated-by): Updated: section:notes
