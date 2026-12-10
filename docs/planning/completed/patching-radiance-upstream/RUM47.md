---
id: RUM47
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-09T05:42:43.305500+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Qwen4 whole-expert split and device-table patches (rad0101, rad0102) become generic helper and placement options on any MoE model config

## Description

Qwen4's helper setup (whole-expert split, rad0101; native device weight tables and prequeue, rad0102 with R3MOE_NATIVE_PREQUEUE) sits outside the shipped build and is named for one model. Turn it into generic helper and placement options on a model config so any MoE model can use whole-expert placement and device tables, and so the shipped build can include it.

## Steps

1. Inventory what each patch changes and which parts are model-specific (Qwen4 shapes) versus generic. 2. Express whole-expert placement as a placement mode next to expert_tiered (x-bigcherry placement keys). 3. Express device tables and prequeue as helper settings derived from model and layout, not constants. 4. Move the code onto the extension points (RUM16 contraction) or archive the patch unchanged. 5. Add the options to the config schema and migrate the Qwen4 config in the same change; delete the experiment recipes.

## Detailed Solution & Technical Design

Inventory (step 1, 2026-12-09, Radiance 2.7.0 pin).

rad0101_qwen4_whole_expert_split (untested, requires rad0002; 82 lines of patch script, one file, arch/qwen4exp_fp8/qwen4exp_fp8.cpp). It lets a native --expert-split list select disjoint whole routed experts per TP rank instead of the width-sharded layout, reusing the engine's expert-split validator, replicated router and local scatter/gather. What is generic: the engine's expert-split ABI and validator already exist; the patch only opts one architecture into them. What is model-specific: the edit sits in the Qwen4 architecture file, and its checks (IQ8R or IQR weights only, remote hand-off only for normal IQ8R TP2) are the narrow qualification of one format and topology. Capability to settle: an architecture-independent partition contract (which model families and weight formats may be split by whole expert, per TP size) checked at plan time, not a Qwen4 branch in the architecture file.

rad0102_native_device_weight_tables (untested; 80 lines, three generic files, core/runtime/ctx.h, ctx.cpp, issue.cpp). A device-only native helper may claim its prepared pointer tables once after a warm step and quiescence; the context keeps the allocation and kernels and the caller owns stream-ordered table updates. Already model-independent. Missing before it can ship: safe turnover of claimed tables across placement generations (a claimed table must not be rebound or destroyed while a prequeued GPU operation references it), memory accounting for the claimed tables in worker_footprint.h and the resource planner, and the refusals of the native prequeue (several helpers, live policy, forced movement, epoch cycling, combine, warm queues) turned into a capability-selected strategy per topology.

Plan. (1) rad0101 becomes a typed placement mode next to expert_tiered in x-bigcherry (whole-expert), validated against a per-architecture capability the architecture declares through its existing extension point; the patch is then archived unchanged once the engine takes the capability, or reduced to that declaration. (2) rad0102 becomes a helper setting derived from model and layout (native prequeue and device tables selected by capability, not by environment option), after the generation-turnover contract is written and tested card-free. (3) Neither is a slim-patch win by size (162 lines together); the win is that the shipped build then contains the feature and the two experiments go. Ordering: RHP24 and RUM16 first, because both settings read the same typed handoff definition.


Design for generic options (2026-12-10, after the start failure was fixed in #2593; no code yet, boundaries below change what the patches are).

State read from the tree. (1) Whole-expert split is already a config key: the model key `expert-split` ("128,128") reaches the engine as `ctx->expert_split` and the engine's `rad_expert_split` validates the list. rad0101 only makes the Qwen4 architecture honour it (rank-local expert range, no width shard) and adds the narrow qualification: IQ8R or IQR weights, remote hand-off only for normal IQ8R TP2, calibration refused. There is no env var; the non-generic parts are the Qwen4 file edit and those literals-in-code format checks. (2) rad0102 is a three-file core patch (Ctx claim API) with no option of its own. Its only consumer is the helper's native prequeue, a compile-time CMake option (`R3MOE_NATIVE_PREQUEUE`, default off, refuses to configure without rad0102) that is further restricted at run time (one static-placement IQ8R helper, power-save, no warm queues, combine, forced moves, policy or epoch cycling). Nothing in YAML selects it.

Proposal, in this order, each its own PR.

A. Whole-expert placement as a validated YAML key (rad0101 shrinks, does not vanish). Keep the model key `expert-split`; add bc-serve plan-time validation from the layout and the container: list length equals tp, sum equals the model's routed experts, every share above the protected-expert floor, and the weight format and topology allowed by a capability the architecture publishes (a list of formats and tp sizes; Qwen4 publishes IQ8R and IQR at tp 2 and 3 today). The Qwen4 architecture edit stays a patch until RUM16 gives architectures a partition extension point; what moves to bc-serve is every check that does not need the architecture's internals, so a bad list fails at `bc-serve plan` with a named reason instead of inside the engine. The remote hand-off restriction becomes a capability field (hand-off needs IQ8R TP2) read by the same validator. Card-free: manifest/validator tests, plus the recording-builder fixture already in tools/lab/radiance/qwen4-multigpu.

B. Device tables and native prequeue as capability-selected helper strategy (rad0102 changes boundary). The claim API is already model-independent but a patch to three core files; it has to ship in the release before the helper can use it without a build option, so: promote rad0102 (it needs its safe-turnover contract and footprint accounting first, as RUM47 already lists), then replace the CMake option by a runtime strategy the helper picks from its own settings, with the refusals (several helpers, live policy, forced movement, epoch cycling, combine, warm queues) kept as the explicit conditions under which it picks the ordinary path. The selection input is a typed handoff field in x-bigcherry (`handoff: {prequeue: auto|off}`, default auto, auto = the helper's own capability test), not an environment variable. The helper never needs a MiB literal: the claimed tables are costed by worker_footprint.h and reach the planner.

C. Delete the two experiment recipes only after A and B ship, with Qwen4 whole-helper and width-sharded started from YAML alone and identical greedy ids (the check #2593 made possible).

Boundary changes this implies: rad0102 is promoted and ships (not archived); the helper's native-prequeue source stops being compile-time-gated; rad0101 stays a patch for the Qwen4 file but loses its format and topology checks to bc-serve plus an architecture capability. Open question for the lead: the native prequeue is marked unqualified for GPU arithmetic, cancellation under load and the historic 200 tok/s (NATIVE_PREQUEUE.md, ENG11 gates); B needs those qualified, which is a measurement task of its own and should not ride on the YAML work. A can start now.

## Code Samples & Guidance



## Files



## Validation

Card-free: expert-split plan-time check tests (#2595), layer-map wait tests, serving component tests 44/44, helper settings round trip, patch package tests (1552). Hardware (Qwen4 IQ8R whole-helper, two 7900 XTX + R9700 head helper): whole-expert split equals the width-sharded helper arm (greedy IDs identical, docs/evidence/2026-12-10-rum47-defer-layer-map-wait); native prequeue off against auto identical IDs sequentially and in repeated concurrent batches, six cancellation rounds under load with no fault, off-vs-off concurrent variation equals the off-vs-auto variation (docs/evidence/2026-12-10-rum47-native-prequeue).

## Effort & Risk



## Standards



## Acceptance Criteria

Owner decision 2026-12-10 replaces the archive wording: rad0101 (whole-expert split) and rad0102 (device weight tables) are promoted into the managed radiance source, the split is the model's `expert-split` option and the prequeue is the typed `x-bigcherry.handoff.prequeue` (auto|off); the experiment recipes are gone; Qwen4 whole-helper starts and its IDs are identical to the width-sharded helper and with prequeue off. NOT measured and left open: the managed DFlash2 rate against the 200 tok/s helper baseline, `expert-split` on a second MoE model, live placement moves with the prequeue (refused unless static), and the release containing the feature (next release).

## Notes

Related RUM16, RUM36, RSC34, RSC35, RUM17.

GPT review: this is not mainly a config change. Three separate capabilities. (a) Whole-expert TP partition (rad0101, one-file edit of arch/qwen4exp_fp8, about 90 lines of patch): needs an architecture-independent partition contract with explicit model and format capability checks; today remote handoff is restricted to normal IQ8R TP2. (b) Device-owned native weight tables (rad0102, three generic core/runtime files, about 90 lines): already model-independent; missing safe turnover of claimed tables across placement generations (a claimed table cannot be rebound or destroyed while a prequeued GPU operation references it); state is still untested. (c) Native prequeue (R3MOE_NATIVE_PREQUEUE, default off): the worker refuses it with several helpers, live policy, forced movement, epoch cycling, combine or warm queues; needs a capability-selected execution strategy qualified per topology. Configuration: one typed placement definition in the serving manifest fed from x-bigcherry.handoff, checked against model and device capabilities, no per-model switches or plugin environment options; unsupported combinations fail explicitly; migrate producers and consumers together and delete the experiment recipes. Budgets come from worker_footprint.h and the serving resource planner, not MiB literals. Slim-patch view: rad0101 and rad0102 are already small; the heavy one is rad0002 (17 files, about 1500 lines of patch script), whose contraction onto extension points belongs to RUM16, RUM20, RUM26. NOTE: moving experts between helpers cannot free engine VRAM. Freeing VRAM for context needs engine-local residency changes (engine-first ownership, RUM36), which placement_candidate_valid() forbids today.

Blocker found 2026-12-09 (RHP24 validation): the Qwen4 whole-helper layout (rad0101 expert split "128,128", two gfx1100 ranks, one gfx1201 head helper, IQ8R, kernels libbciqr,libr3d-bc,libr3moe,libref, p2p off) does not start on the current tree, even with a plain main build (experiment qwen4-whole-expert-device-tables, build qwen4-native-prequeue). The planner's measuring engine fails: "[r4d] all-reduce group timed out at 1 of 2 ranks", then "kernel 'ar_oneshot_2rank_exact_host' (libr3d-bc) failed to initialise ... called in the wrong phase" on both ranks, and bc-serve reports "native v3 measuring engine failed or produced incomplete plan/rank output". Same config without expert-split and helper, and the shipped qwen4-tp2-xtx-iq4r config, start fine on the same build; the width-sharded helper arm (no expert-split) starts and serves. Reproduce: build `bigcherry build --lane radiance:qwen4-native-prequeue:linux-radiance --experiment qwen4-whole-expert-device-tables` from main, then `bc-serve serve <name> --native-config <yaml>` with the scratch arm `whole-helper.yaml` (port and kernels adjusted, histogram not set) under a `gpu` lease. Scratch: <dev-root>/tmp/bigcherry/rhp24/run-q4-base/measurement-attempts/*/engine-measuring.log (the 2-rank errors start at its line 20). Not yet bisected: candidates are rad0101 against 2.7.0, the removal of libr3 from the kernel list the harness used (it named libr3 and a 2.6-era build), or the host all-reduce rendezvous timing. It must be reproduced and fixed before rad0101 or rad0102 are touched.

Cause found 2026-12-10: docs/evidence/2026-12-10-rum47-start-failure. Rank 1's declare waits 62.8 s in total on 40 remote-MoE layer-map consumes by the helper (rank 0 publishes none), so rank 0 reaches the collective rendezvous 62.8 s early and its 60 s barrier fails first. Fixed in #2593 (2026-12-10): publish_layer_map no longer waits; the wait for helper consumption moved to the first mailbox instance init. The whole-helper layout starts and its greedy ids equal the width-sharded arm (docs/evidence/2026-12-10-rum47-defer-layer-map-wait). The blocker is cleared; step A (plan-time expert-split check) is #2595.

Radiance v2.8.0 bump triage (2026-12-10, pin-bump #2602): verdict patches-affected. 926 changed files, 71 patch target files, 4 rewrite-anchor files; the only failures outside patch anchors were the libr3d-bc mxfp4a8 A-base rewrite (now overflow-safe) and the deleted `libr3d/r3dh_i8_layout.cpp` (libr3d-bc now includes upstream `libhalo/halo_fp8_layout.cpp`). rad0101/rad0102 apply on 2.8.0; rad0102 needed `wtab_acc_.patch.n`. Contained ABBA showed no decode loss (docs/evidence/2026-12-10-radiance-280-bump).

Closed 2026-12-10. Evidence index: docs/evidence/2026-12-10-rum47-start-failure (cause), docs/evidence/2026-12-10-rum47-defer-layer-map-wait (fix, whole vs width IDs), docs/evidence/2026-12-10-rum47-native-prequeue (equality, cancellation, off/auto canary), docs/evidence/2026-12-10-radiance-280-bump (2.8.0 bump the work ran on). PRs: #2589, #2593, #2595, #2604 (typed prequeue), #2610, #2611 (rad0102), #2612, #2616 (rad0101). Open, not RUM47: managed DFlash2 rate against 200 tok/s, a second MoE model for expert-split, live placement with the prequeue.

## Change Log

- 2026-12-09T05:42:43.305500+00:00 (created-by): Created by bigcherry-1
- 2026-12-09T05:43:45.149541+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-09T05:49:35.283389+00:00 (updated-by): Updated: section:notes
- 2026-12-10T02:41:23.076926+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-10T02:41:30.979742+00:00 (state-transition): State: pending → completed
- 2026-12-10T02:41:45.159565+00:00 (updated-by): Updated: section:notes
