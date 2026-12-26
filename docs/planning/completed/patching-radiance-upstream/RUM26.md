---
id: RUM26
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-05T00:08:05.714854+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Core target: remote helpers run on the engine's own blocks and kernel selector, then delete the private helper kernels

## Description

Owner direction 2026-12-05/06: helpers are driven by reusing the engine's blocks and kernel selector, so a model needs no helper work of its own, an improvement to either reaches the other, and redundant code is removed. Core target of the helper line of work (RUM16, RUM22, RUM25).

Current state (2026-12-18): N4 merged (#3104, 94c094e5e). All four admitted formats W4NL64, IQ8R, IQ2_XXS and IQR use native expert execution; obsolete private dispatch remains. Duplicate loading, selection and accounting remain open.

## Steps

- [x] 2.5.0 matched baseline and handcrafted Flash-Next replay/release gate (#2241/#2246).
- [x] W4NL64 many-row provider in libr2, ordinary selection and private many-row deletion (#2276/#2285); retain row-level Gate E evidence.
- [x] N4 native W4 cutover qualified and merged (#3104); rad0111 promoted (#3169).
- [x] C1: prove format admission, delete unreachable private dispatch and lifecycle branches. Preserve completion events, prequeue, cancellation, exact-once and placement.
- [x] C2: audit scratch consumers; delete unused allocations and reconcile worker/serving footprint estimates atomically. Verify allocated bytes and placement.
- [x] C3: remove unused launchers, selectors, settings and timing after consumer audit (including replay/lab); preserve native provider rows and transport. Retire rad0012 only after consumer migration; retain rad0102 and rad0111 until equivalent native interfaces exist.
- [x] C4: qualify each slice against merged N4, with native-to-native identical replies, A/A and alternating A/B, fixed then normal placement, component tests, production build and CI. Record evidence and merge. Full IQ2 model and release Gate E remain open.

Remaining scope agreed 2026-12-22. Earlier N4 and cleanup results stand.

1. Resolve helper operations through the engine block and selector. Remove remaining selection lists and pins only after proving the issued rows. rad0012 is already archived.
2. Verify whether any private W4 small-row launch remains after N4. Remove a reachable one only after comparing native small forms against its control. If absent, record the call graph and close this step without reviving a private implementation.
3. Audit quantise, scatter, gather and reduce individually. Reuse a matching native row or document the precise semantics preventing reuse and measure the remaining cost.
4. Remove selected-weight loading from this delivery. rad0092 is confined to the selected-load experiment. Check consumers before retiring the experiment separately. Retain rad0102 until upstream provides device-table claims.

## Detailed Solution & Technical Design

Use the declared ExpertForm and operand layouts in native_helper_executor.h to instantiate MoeQ for the helper device. Let normal selector eligibility decide by operation, geometry, dtype and device. Distinguish the stored_expert_form bootstrap before declaration from an execution capability list. Never turn an unknown format into an implicit fallback. Preserve prequeue safety checks, mailbox ordering, completion, cancellation, expert ownership and placement. Leave loading and accounting unchanged. Keep the current execution default until paired proof.

For W4, follow both device-selected small and many-row tables from declaration to issue. Compare the resolved instance, bindings and actual issued row on each card. For every handoff transform compare layout, rounding, row order, weighting, aliasing and synchronization. A transport fence must remain with transport even when a native row can perform the arithmetic. Unsupported execution must fail before enqueue.

## Code Samples & Guidance

```
for declared operation in MoeQ(helper_expert_form, operands):
    row = registry.resolve(operation, geometry, dtype, card)
    if missing(row) or unsupported_binding(row): refuse_before_enqueue(operation)
    retain(row.instance, row.layout, row.scratch)
for W4 shape in reachable_device_table_calls:
    compare(selected_row, issued_row, bindings, output, elapsed)
    remove_private_call_only_after_parity()
for transform in [quantise, scatter, gather, reduce]:
    if equivalent_semantics_and_timing(transform): reuse_engine_row()
    else: record_counterexample_and_cost(transform)
assert selected_load absent from serving composition
keep device_table_claim until upstream replacement passes parity
```

## Files

engines/radiance/components/moe-remote/ (native_helper_executor.h, r3_moe_worker.cpp, native_helper_* tests), engines/radiance/recipes.toml, engines/radiance/patches/rad0102_native_device_weight_tables/, relevant device kernel libraries.

## Validation

- Unit-harness output hashes per moved kernel per helper architecture; timing judged against an A/A floor.
- Temperature-0 canaries for the four goal models; Gate E on the release that carries a cutover.

Smallest disproof per step. Remove one eligible row in a CPU selector fixture and require a named refusal before enqueue. Replay one small W4 device table on both sides of a row boundary. Try a repeated destination and nontrivial route weights for scatter and reduce. Compare production composition with the experiment excluded. Stop on any silently selected substitute, output mismatch, double completion, changed placement, or repeatable loss outside matched A/A spread. Preserve the existing implementation for that slice. Compare Flash-Next in alternating order with fixed then normal placement before any serving change.

## Effort & Risk



## Standards



## Acceptance Criteria

Each reachable expert operation uses normal engine selection and declared bindings. W4 dispatch and every private transform have either deletion evidence or a specific retained reason with measurements. No duplicate selected-weight loader enters production. Preserve the handcrafted Flash-Next anchor, same-pin A/A and A/B evidence, four model canaries, unchanged transport and exact-once completion. No slower steady decode or end-to-end delivery beyond control spread. Retain rad0102 as the named upstream dependency.

## Notes

Owner agreed 2026-12-05: Flash-Next is the baseline and the acceptance test for this item. It compares engine-run helpers and the native extension points against the handcrafted helpers on the same model, cards and requests.

- Record a fresh Flash-Next baseline from the handcrafted W4 helpers before the cutover, while those kernels still exist, and keep it as a fixed anchor beside the previous-release comparison, so small losses cannot add up unnoticed.
- Every kernel or helper change: unit harness hashes and timing. Changes to the hand-off, helper execution or expert kernels: Flash-Next old against new, alternating in one session, before merge; a release carrying them also runs Gate E and the stored-baseline comparison.
- A regression is judged against the old-against-old spread of the same session, not a chosen tolerance. Changes that can alter numbers also run the output-quality comparison.
- Flash-Next does not exercise IQ8R or IQ2 helpers, 32-bit route weights, a clamped gate or experts split across ranks; the 27B IQ8R layout and DeepSeek need their own small baselines.

2026-12-13 D2-2B disposition (GPT read-only audit, checked against main): the private helper configuration (rad0012: bc_r4d_configure_helper, bc_r4d_helper_config, BcR4dHelperConfig, and the two MoE launch pins) stays as the recorded exception for now. Findings: rad0012 itself edits three stock libr4d files and only its trace switch (r4d_trace_on) is read inside stock code that libr3d-bc cannot override; native, fp16, ahalf and moe_probe are read by our own rewrite and could become declared libr3d-bc options. But declaring options alone is a no-op for the helper: the selected W4 row has no init callback and the helper launches with a null instance, so a cutover needs instance-aware W4 execution, owned rows for gfx1030 (still stock libr2) and gfx1201 (stock libr4d), and the two pins (stock default 0 differs from the shipped down-tile 1) moved to per-instance selection. That is three PRs with an alternating Flash-Next old/new run on the cards at the cutover, to retire three private symbols; the gain is the aim of fewer managed edits, not performance, and the risk lands on the Flash-Next helper path. Not realistically achievable at acceptable risk now; revisit when libr2d-bc/libr4d-bc own the helper rows (D2-4) and the next Flash-Next window is scheduled anyway. The sequence if taken: A declare options and make owned rows instance-aware, B helper resolves options and launches through retained instances (cutover, Flash-Next A/B), C archive rad0012 unchanged and delete the private symbols; stock refusal trace is the recorded exception (retire the helper-specific diagnostic or own the boundary).

Owner 2026-12-05: Radiance extensions are the target, and the work is to be thorough. Performance rule: a kernel registered as a plugin row is the same device code, so a slower generic kernel is never adopted in place of a faster one; the faster one is published as a plugin row. This supersedes the option of accepting the measured W4 shared-kernel loss. Unverified: whether the W4 down projection's inputs (device-selected layer tables, dropped routes) fit a standard op or need a plugin-declared op.

Outside extension points today (starting list for the inventory, checked against Radiance 2.5.0): (1) the remote hand-off is a managed core patch plus our own operations; (2) W4 and FP8 helpers load the kernel library themselves, look rows up by name and launch private forms; (3) the gfx11 and gfx10.3 libraries are built by rewriting upstream kernel sources; (4) those libraries build upstream's shared kernel library under a renamed export because its build names no extra card types.

2026-12-06 reading of 2.5.0 docs/PLUGIN.md and rad0002, for the second-card hand-off (not tested). Plugin kinds are kernel, architecture and quantiser only. A kernel launch may not synchronise or use hipLaunchHostFunc, so a kernel row cannot run the host side of the hand-off. The graph-side edits (MoE block, HyperConn block) sit in headers that architecture plugins compile in: they could belong to an architecture plugin of our own, but the engine matches one plugin per (arch, quant) with no fallback, so that means owning each served architecture plugin. The engine-side edits (planner placement, bringup, step ticket and admission, fault interrupt, shutdown) have no extension point in any plugin kind. Likely shape, to be checked: keep a small core hook for the lifecycle, put the kernels and ops in a kernel plugin, and shrink the block edits to one adopted call each; a generic per-step host-participant hook would be an upstream request.

2026-12-06 design review verdict: proceed with a helper-isolated row; making it engine-visible needs full op semantics first. Host-side bring-up, admission, placement, per-step participation, fault interrupt and shutdown cannot be kernel rows.

2026-12-06 re-plan: RUM19's remaining execution work moves here. The FP8 migration step of the earlier slice order is replaced by deletion.

2026-12-06 owner: helpers are driven by reusing the engine so both align and benefit from enhancements to either. Judge every step by that. Also delete the abandoned route sidecar (route_sidecar.h and its two tests, 1214 lines): outside its own tests only the lab qwen4-native-expert-contract tool refers to it, and production wiring was removed in 58ac80a75.

2026-12-06: the route sidecar is not deleted: it is parked in tools/lab/radiance/route-completeness under RUM31 (owner). This supersedes the earlier note listing it for deletion.

2026-12-06 measured on gfx1030 (2.5.0, Flash-Next captures, A B A B): the private W4 many-row kernels run only on this card in production and are 3.3 to 5.2 times faster than libr2's moe_gemm_q row at 64 rows and above (A/A spread up to 2.4%); at 9 rows the GEMV is about 5% faster than the private rows. Outputs match at 2048, 1728, 393 and 64 rows and differ at 1024 and 256 (cause not yet known). Hence the step above: a libr2 row, no separate helper plugin. The XTX helpers already run the engine GEMM.

What the helper still implements itself, with file and line and the native replacement for each: docs/evidence/2026-12-06-radiance-extension-review, table B1; the engine-side seams that give the most shared benefit are in B2. Test of success: after the migration, an improvement to an eligible Radiance MoE kernel, activation operation, weight layout or loading path needs no separate helper change.

2026-12-15 review (docs/design/radiance-patch-reduction-review-20261215.md section 5). Scope restated: RUM26 is a maintenance and duplication project, not a speed project. The 108 to 117 us a handed-off layer costs the helper is 75 to 83 us of matrix multiply at near memory bandwidth on the XTX cards (the XTX helpers already run the engine's row) plus 10 to 18 us pickup and small kernels; moving the helper onto the native block is expected to change that by no more than about 10 us either way (unmeasured), so acceptance gates on no regression, never on speed. Size: delete about 2,000 to 2,500 lines of private helper code (moe_lane_*, the W4/FP8 runner part of moe_remote_gpu.h, format tables) and let rad0012 and rad0102 go. Work L, five to eight slices each needing a gfx1100 and gfx1030 window. First blocker unchanged: the private W4 many-row kernels are 3.3 to 5.2 times faster than libr2d's row at 64 rows and up on gfx1030, so the row is ported first (RUM25). Stale wording to ignore: any step that promises per-step speed from unification.

2026-12-16 status by step, card-free, read from main (moe-remote/moe_remote_gpu.h unless named; the structure was read, not every body). The W4NL64 format takes the helper's own branch of enqueue_lane (l.1001-1360, about 350 lines); native_format() (l.322) is IQ2, IQ8R and IQR only, which run the engine's MoeQ through NativeHelperExecutor (native_helper_executor.h 272 lines; prepare_native_lane 1529-1565, enqueue_native 1565-1719).
- W4NL64 on the shared block: not done. Many-row GEMM runs a provider row (libr2d-bc/r2_w4_rows.hip, 443 lines). Still private: small-row GEMV (moe_lane_gemm.h 180 lines, select_gemv/launch_gemv 239-325, gemv_geometry.h), front (moe_lane_front.h 400 lines), reduce (moe_lane_reduce.h 195 lines), lane_quant (moe_lane_quant.h 117 lines, default on, a measured win recorded in component.toml, so not a free delete). gather_ is selected and its scratch sized (1832, 2425) but never launched on the W4 path.
- IQ8R/IQ2 operand declaration: partial. The expert form comes from the engine declaration (adopt_expert_form 836; stored_expert_form and set_expert_form in native_helper_executor.h) but the executor builds its own wire buffers and activation choice, and select_weight_format (334-440) is a per-format switch.
- Registry selection: partial. select_row(op, geometry) is used for moe_gemm_q, quant and gather; no row-name lookup found. Left: format lists (moe_backend.h 222 lines, serving/experts.cpp 504 lines), plugin_paths/load_plugin/pin_export (1773-1879), the two pins (1855, 1865) and rad0012 (76 lines).
- RUM14 loading and residency: partial. plan_weight uses the selected row's layout and relayout hooks, but per-format plane choice, sizing and upload stay helper-owned: stored_bytes 1879, canonical_pair 1948, layout_params 1969, plan_weight 1977, load_plane_data 2056, transfer_plane 2072, upload_weight 2087 (about 380 lines), slot_plan/allocate/load_layer 566-702, device pointer tables 2259-2329.
- Private quant/scatter/gather/reduce: not done for W4 (about 900 lines in moe_lane_{front,quant,reduce}.h). Open question: whether the shared inverse/gather rows reproduce the helper's summation order bit for bit (exact-once chunk publish, poison, float route weights).
- Graph-derived hand-off type/layout: partial (the form travels). Refusal by native eligibility before enqueue is not verified end to end.
- Hand-off reduced to transport, ownership, placement and lifecycle: not done; moe_remote_hook.cpp (1476 lines) and moe_mailbox_ops.hip (1475 lines) still carry execution parts; their execution share is unmeasured.
- rad0102 exit: not done; blocked on the W4 small-row row consuming device weight tables through the native claim.
Slice order by deletable code and risk: S1 W4 weight discovery, sizing and upload onto the native planner and declared weight information (about 300-380 lines); S2 dead gather_ selection and format tables derived from selector eligibility (about 150 lines); S3 W4 small-row row with device weight tables in libr2d-bc/libr4d-bc (unblocks the two pins and rad0102; deletes moe_lane_gemm.h, the gemv selection and both patches, about 500 lines; needs a window); S4 reduce/scatter on shared rows; S5 front and quant (only after a measured need). One Flash-Next window validates S1 and S2 together.

2026-12-16 later: delivered, kept with reasons, and the S3a read (no checkbox above changes: each step still has open work).
- S1a delivered (#3028): the helper's sizing of a matrix's code and scale planes now comes from the layout the selected row declares (moe-remote/weight_footprint.h, primed once by prime_weight_layout, shape-checked against the declared expert form); the per-format size arithmetic and the IQR size table are deleted. S1b/S1c (plane choice and native staging) stay open as recorded reasons: Radiance's own planner (plan_container_weight, RelayoutPool, sweep_container) is internal to core/engine_load.cpp, there is no public loader API, and WeightInfo exists only inside a declared Program, which the W4 private path does not have. They move with W4 onto the native block (S3c) or when a lead-authorised upstream interface exists; nothing is invented in vendor.
- S2 delivered (#3029): the dead gather_ row selection, its required-row check and its scratch are deleted (it was never launched on the W4 path).
- S2, kept with reasons: the format tables stay. matrix_bytes and the MOE_FMT ids in moe_backend.h are the placement contract that select_owned and layout_fits cross-check, and the ids are wire values; archs.yaml formats are data; backend_accepts in serving/experts.cpp runs in bc-serve before any helper exists, so it cannot ask the helper's selector. Revisit only if the engine exposes a format query to bc-serve.
- S3a read (docs/design/rum26-s3-w4-native-lanes.md): libr2d-bc's W4 row (r2_w4_rows.hip) already admits M from 1 (OutputLane for GU up to 309 and DN up to 922 rows, Quad16 above), so for gfx1030 the registry row already covers the small lanes the private GEMV serves. There is nothing to write until measured: tools/lab/radiance/w4_small_rows_ab.sh (#3032) launches the private lane_moe_gemv_w4h2 and the owned OutputLane kernel on identical operands at M = 1,2,4,8,9 (GU and DN) and prints us per call, the ratio, the A/A spread, bit equality, rel_l2 and max_abs. If the row is within the spread, S3c needs no new row and the GEMV deletion is selection only; if slower, the fix is a small-M form inside the owned row (gfx1030) and an owned row for gfx1100/gfx1201. The two kernels sum in a different order, so exact equality is not expected; the correctness read is rel_l2 and max_abs. The harness compiles for gfx1030, gfx1100 and gfx1201 and has not been run on a card.
- Guards delivered alongside: the model-name guard (#3030) fails on any model or serving-config name in code under components, patches and tools/bigcherry outside a reasoned allow entry; patch.toml `architectures` (#3033) lets a patch declare the architecture plugin it edits; the platform power journals and the retired pid-file reader no longer carry a model name (#3034, plan item RUM50).

2026-12-16 S3 small-row GEMV: done and measured (figures from the lead's Gate E runs, flashnext-4gpu). Owned W4 Gemv rows in libr2d-bc, libr3d-bc and libr4d-bc serve the small lane; the helper's private GEMV, its selection, settings, debug buffer and legacy bench are deleted (#3062), with bc-serve records-migrate for stored manifests. 2090.28.2 regressed decode (89-110 tok/s against 134.4 on 2090.28.1) because the gfx1100 and gfx1201 rows declared a ceiling on M and the helper selects its row once at its row capacity; fixed in #3067 (2090.28.3: 132.7 on the stored plan, 133.2 on a measuring start, gfx1100 helpers log moe_gemm_q -> moe_gemm_w4a8_gemv_bc, gfx1030 moe_gemm_w4a8_rows_bc). S1a (#3028) and S2 (#3029) shipped in the releases these runs used, so the same runs cover them. What was called S3c here is the design's deletion slice (S3d) without the pins: the helper does not declare W4 to MoeQ, the two pins and rad0012/rad0102 remain.

2026-12-17 N4 closed again after the patch evaluation; the private W4 small lane stays (design: docs/design/rum26-s3-w4-native-lanes.md, "Result"). The W4NL64 lanes ran the engine's expert block with the native pre-queue (PR 3104, branch node/rum26-n4-w4-native, kept as a pointer, not merged), Flash-Next four cards, two builds timed A B A B by the lead. Quality: KL against main's own reference over 4 documents, 8240 positions, mean 1.26e-7, p99 8.2e-7, top-1 100% for main against itself and for the native build, pre-queue on and off (large lanes only: the 2048-row score chunks). Speed: 23.20/23.28 ms a step against main 22.73/22.53 (build before the later main fixes); rebuilt on main with the GEMV zero-fill and combine fixes (PR 3117, 3122, 3124, 3125) 22.78/22.82 against 22.58/22.55 for an installed main that lacked PR 3124 and 3125 (worth about 0.6 ms), so about +0.8 ms a step (+3.5%) against an equal main; first token 8.74 against 8.68 s. Step split, same layout: engine wait p50 110.9 to 118.3 us; helper GPU p50 104.7/102.8/127.2 to 110.5/108.6/133.2 us (a flat +6 us on the 7900 XTX pair and the 6900 XT), round trip +1 to +5 us. Cause, from the code and the helper log, not from a kernel trace: a native small request launches the pre-queue front, six recorded block dispatches and the finish kernel (8), the private lane front, gate/up, gated quant, down, reduce and publish-done (6), at about 3 us of chain gap an ordered dispatch. The two extras are in Radiance's MoeQ block, not in our files: the sort/scatter is its own dispatch (the private front routes inside its one block), and the gather writes device memory that the finish kernel copies to the engine's mapped plane (the private reduce writes the plane). A kernel list could not be taken: Radiance's runtime aborts in its memset under rocprofv3, and ptrace attach is refused in the container. Large lanes: copying every row in and out made a 28k-token first token 9.02 s against 7.54 s on main; moving only the routed rows brought it to 7.65 s, which is why the native lane ships that form. Replay output differs from private only in float16 rounding by executor capacity (rel L2 5e-8 to 7e-4 against a 5e-3 line); a fresh executor reproduces private bytes. Patch idea (evaluated below): a route-in-block variant of the MoeQ step (the front kernel already holds the routes) and an output the gather writes straight into caller-supplied mapped memory would remove both dispatches; with them the native lane would match the private one in dispatch count. Kept from the branch and landed separately: the publish barrier (PR 3111), the chunk marks on every native large request (PR 3107), the undeclared-layer fix in the pre-queue (PR 3133). The routed-rows form for native large lanes is on the branch only; IQ8R and IQ2 large lanes on main still copy every row (unmeasured there). Patch evaluation, same day, on the lead's card windows (installed 2090.30.8 as the main arm, A B A B): the native lane's dispatch count was reduced to the private lane's. Two changes, neither a Radiance patch: the front kernel writes the routing sort and the executor passes ext_scatter to MoeQ::step (the block's own scatter dispatch goes; no measurable gain alone: 22.19-22.23 against 22.19 ms a step, replies identical), and the block's counts are declared as the core's routing table (rad_route_table), so the end-of-pass routing report no longer records a copy of them every request (that was the sixth record; the helper log line then reads 4 records plus front and finish, 6 launches like the private lane). With both, main 21.83/22.02 ms a step against 22.50/22.60 (+0.6 ms, +2.8%) and the slowest helper's GPU time equal (124.5 against 127.4 us). Instrumented step split: engine wait p50 108.8 against 112.8 us, round trip +5 us on the slowest helper, step 22.77 against 22.91 ms. So launch count and helper GPU time are not the cause; the remainder is in wait and round trip (publish or finish latency, or engine-side), unmeasured, with no testable hypothesis on the existing builds. N4 stays closed with the private W4 lane kept; branch node/rum26-n4-w4-native (the native W4 lanes, sparse large lanes, ext_scatter and route-table commits) is kept as the pointer and PR 3104 is closed. The direct-to-mapped output idea is dropped: the finish kernel replaces the private lane's publish-done and holds the copy, so it adds no dispatch.

Final N4 qualification: PR 3104 merged at 94c094e5e. Flash-Next private 21.47/21.40 ms versus native 21.32/21.32 ms. TTFT 8.663/8.768 versus 8.800/8.813 s. KLD mean 0.05627 on both over 8240 positions, large lane only. IQ8R and IQR replies identical. Full IQ2 model gate open. See PR 3104 qualification comments 7839193292 and 7839368364. Cleanup requires native-to-native parity.

2026-12-18 cleanup slice in progress (local commits 9e22aa7d8 and 842a28a63): deleted redundant private enqueue body; native dispatch and explicit unsupported-format refusal remain. Production build plan 112d017365dff3249d3f0039751b2bcc passed. Ten configured component tests passed: slot pool, footprint, native prequeue contract, W4/IQR declarations, mailbox completion, replay memory and three combine tests; offline Radiance patch package test 7 passed, 29 skipped. Flash-Next native A/A six starts: 21.20–21.32 ms/step, 8.788–8.846 s TTFT, identical replies. Alternating N4 versus cleanup: 21.32/21.10, 21.25/21.27, 21.19/21.30 ms/step; TTFT 8.793/8.813, 8.808/8.806, 8.803/8.808 s; replies identical, all helpers native prequeue, both lanes used, matching request counts and zero placement/journal faults. IQ8R identical replies, 11.33/11.31 ms, 5.269/5.281 s; IQR identical replies, 20.33/20.33 ms, 7.021/7.019 s; both lane types, matching counts and zero placement/journal faults. IQ timings are single regression pairs, not A/A performance qualification. Lease released and no KFD processes remained. Raw evidence <dev-root>/tmp/bigcherry/rum26-cleanup/{aa,ab,iq8r,iqr}. IQ2 full-model qualification, CI and remaining lifecycle/memory/selector cleanup remain open.

Replay gate unresolved: tools/lab/radiance/w4-replay-hash.sh against merged N4 and cleanup produced no replay_hash lines despite wrapper exit 0. Unfiltered N4 invocation with the three-helper Flash-Next manifest fails before replay at GPU lane preparation; replay lane_plan builds one-helper/one-rank lane dimensions while the initial Runner configuration uses the manifest topology, a likely size mismatch to verify. No replay parity claim; investigate with a compatible single-helper manifest or correct the harness in its owning scope before merge. Raw logs <dev-root>/tmp/bigcherry/rum26-cleanup/replay*.log. PR #3178 auto-merge disabled until the gate is resolved.

Replay repair merged #3179 (bf8ef81aec): compare and replay prepare their one-helper, one-rank topology before lane setup, and the captured W4 host oracle uses the already-transformed q/s products in float. Production build c49b977dac9c6986c48c0af5efa27b57 passed. Leased gfx1100 original 2048-row capture: rel_l2 0.0012048441 (<0.005), hash 90571fc20707b93e; synthetic one-row exact and eight-row rel_l2 0.00035912531. Raw evidence <dev-root>/tmp/bigcherry/rum26-cleanup/replay-precision-test.log and replay-synthetic-final.log. Cross-build cleanup replay identity remains to be measured; IQ2 full-model remains open.

Replay gate for the private-enqueue deletion now passes with the merged #3179 harness repair: rebuilt cleanup production plan 9a6dbdeb8b53ca0c8ad17db3b2f5d5ea and repaired N4 baseline both produced hash 90571fc20707b93e for the 2048-row capture; each host comparison returned rel_l2 0.0012048441 (<0.005). Evidence <dev-root>/tmp/bigcherry/rum26-cleanup/replay-precision-test.log and replay-cleanup-final.log. This resolves the earlier replay blocker for that capture; broader lifecycle, memory/accounting, selectors and IQ2 full-model gates remain open.

2026-12-22 (AEDT): RUM14 superseded into this item. Its one surviving deliverable is the step already listed here: native selected-weight loading and residency (host half: rad0092_selected_load, not composed).

2026-12-22 (AEDT) narrowed (lead's decision). What remains, and nothing else: (1) helpers select by operation and geometry only; remove format lists and retire the pins. (2) Remove the remaining W4 private dispatch, after the RUM25 small forms are measured not slower. (3) Replace private quantise, scatter, gather and reduce with shared rows, or record why each stays. (4) Drop the selected-weight loading taken from RUM14 (rad0092_selected_load, not composed) unless a measurement asks for it. rad0102 stays until upstream has a claim API for device weight tables. Open steps above that are not in this list are not pursued.

### Helper operation inventory, 2026-12-24

Read the worker at d5bfadb86 with the 2.12.1 MoeQ header. This is a source audit. Actual issued row names still need a trace before changing selection.

| Worker site | Engine owner or retained responsibility |
|---|---|
| W4 up and down, including small requests | NativeHelperExecutor declares MoeQ and its step issues the two cohorts through moe_gemm_q with token then sorted activations. No separate W4 small GEMM launch was found. The worker's select_w4_rows checks equal layout providers and the loader uses layout and relayout. Preserve those callbacks pending binding proof. |
| Gated activation | MoeQ declares gq_exp and issues it on the unfused path. select_w4_rows also requires gated_had_quant_fp8 at capacity. gated_quant_ only feeds that check and the unread gated_had_ field. First candidate for removal after proving native device bands and refusal before enqueue. |
| Input activation | The only direct launch_on caller uses had_quant_act_fp8 or had_quant_act_i8g for the comparison path. Keep comparison separate from admission. lane_prepare_activation_v and the sparse form copy published pairs or BF16 rows, with lane_mark_rows selecting touched rows. A standalone quantizer would change the mailbox contract. |
| Sort and scatter | MoeQ owns moe_scatter or its inverse form outside external scatter. The external path requires no protected experts, no inverse scatter, at most 512 experts and at most 256 routing slots. native_sort_kernel writes sorted indices, offsets and counts. Compare against the engine sort before removing it. native_dynamic_front also handles request readiness and staging. |
| Gather and completion | MoeQ issues moe_gather or moe_gather_inv with route weights. lane_native_rows copies completed rows with a mask. native_dynamic_finish and lane_publish_done order publication, cancellation and sequence visibility. Preserve transport ordering when measuring arithmetic separately. |
| Provider settings | Worker load_plugin still broadcasts prefill form and down tile pins. Trace both settings on every provider before deleting either. Keep IQ2 layout selection, expert-table claims and loader accounting independent of launch selection. |

First falsifier for removing the redundant gated check is a W4 declaration that cannot bind a required device band yet reaches enqueue. Compare small and full requests, including prequeue, with the same registry and unchanged slot costs. Retain the current path if the issued rows or rejection boundary change unexpectedly.

2026-12-25. One remaining step: remove the redundant gated-kernel check and the two launch settings that the worker still sends, after a trace shows that no row changes; codex-rum64-212. The other private operations stay, with the reasons in the inventory of 24 December. No private W4 small launch is left, and the selected-weight loading is not pursued.

2026-12-26. The redundant gated-kernel check is gone (#3709). One step left: the worker still sends two settings to every kernel library (`r4d_moe_gemm_pin_prefill` when a form is stated, `r4d_moe_gemm_pin_down_tile` always). Trace the issued rows with and without them; remove each that changes nothing, and record the reason and a measurement for one that stays. Owner codex-rum64-212.

2026-12-26, last step (bigcherry-4; scope agreed with bigcherry-3): both launch pins are removed from the worker and from libr2d-bc, libr3d-bc and libr4d-bc. The moe_form pin never acted (the profile states 0). The down-tile pin was sent as 1 by default and kept the down projection's prefill form on 128 columns. Card, flashnext-4gpu on main a37e21b64, starts pin 1, 0, 0, 1 (manifest handoff.moe_down_tile true and false), five cold 34.5K-token prompts a start: mean 11.589 s with the pin, 11.608 s without (+0.17 %, within the spread of the starts), no fault. That the 256-column tile was issued was not shown. Both manifest fields stay, accepted and unused; the worker prints one line when one is stated other than its default, and the S8 lab refuses to measure handoff.moe_down_tile. Served helpers now follow the unit's own tile rule.

## Change Log

- 2026-12-05T00:08:05.714854+00:00 (created-by): Created by agent
- 2026-12-05T00:08:18.836222+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-05T01:55:08.655028+00:00 (updated-by): Updated: section:notes
- 2026-12-05T12:24:56.829087+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-05T15:52:46.741188+00:00 (updated-by): Updated: section:notes
- 2026-12-05T22:34:25.101613+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-12-05T23:03:39.891976+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-05T23:22:43.297995+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:31:06.552088+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:39:51.614087+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria, section:notes
- 2026-12-05T23:43:11.685347+00:00 (updated-by): Updated: section:description, section:detailed_solution
- 2026-12-05T23:51:14.738398+00:00 (updated-by): Updated: section:notes
- 2026-12-06T13:23:35.528665+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-14T14:11:23.070376+00:00 (updated-by): Updated: section:steps
- 2026-12-15T12:46:15.319150+00:00 (updated-by): Updated: section:notes
- 2026-12-16T13:30:24.767805+00:00 (updated-by): Updated: section:notes
- 2026-12-17T14:57:10.903217+00:00 (updated-by): Updated: section:steps

## Reviews

- RV9874
- 2026-12-18T12:29:46.665291+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-18T13:10:37.659916+00:00 (updated-by): Updated: section:notes
- 2026-12-18T13:54:43.187566+00:00 (updated-by): Updated: section:notes
- 2026-12-18T13:58:39.853612+00:00 (updated-by): Updated: section:notes
- 2026-12-18T18:35:58.292957+00:00 (updated-by): Updated: section:notes
- 2026-12-18T18:43:29.777625+00:00 (updated-by): Updated: section:notes

C1 and C2 card runs (flashnext-4gpu, two_build_check, 240 greedy steps, 28476-token prompt):
- C1 (#3183): installed 2090.33.1 A/A 20.85/20.97 ms/step; A/B against the C1 build A 20.61/20.89/20.97, B 20.69/20.85/20.97; every reply identical.
- C2 (#3187): main with C1 (A) against C2 (B): A 20.95/20.84/20.99, B 20.85/20.82/20.87 ms/step. Replies differ (B 248 steps): the smaller lane footprint raises the derived helper budget, so the helpers own 9723/9723/1583 experts instead of 9587/9587/1549 (+306, about 0.72 GiB). Same class as the N4 combine-rounding result.

C3 landed (2026-12-19): #3194 (private lane kernels, selftest, zero-valued service timing, `expert_special`), #3196 (`fuseroute` and `lane_quant` settings, records-migrate strips them), #3198 (lab oracle and benches for the removed kernels). Card A/B on flashnext-4gpu, installed 2090.33.2 against each PR, replies identical: #3194 A 20.72/20.76, B 20.85/20.98 ms/step; #3196 A 20.82/20.84, B 20.93/20.91.
C3 exceptions, not retired:
- rad0012 (helper kernel config): live consumer. The worker configures every kernel plugin through `bc_r4d_configure_helper`; retiring it needs the D2-2B work (instance-aware W4 execution, owned gfx1030 and gfx1201 rows, per-instance selection of the two launch pins). rad0102 stays.
- Policy lane service source (`LaneServiceSource`, `SharedTailServiceSource`, the effect gate and the `tail_lane_*` calibration quantities): the signal has been empty since the native path stopped feeding it, but calibration settles only after the effect-window stage, so removal redefines policy calibration (about 450 effect/service references across the worker policy headers and tests, plus manifest fields, calibration record kinds and stored fixtures). Tracked as RUM54 (policy calibration without the lane service and effect stage).
- 2026-12-21T23:31:16.837578+00:00 (updated-by): Updated: section:notes
- 2026-12-22T02:21:05.069085+00:00 (updated-by): Updated: section:notes
- 2026-12-22T14:18:15.975160+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-22T14:23:24.760678+00:00 (state-transition): State: pending → in_progress
- 2026-12-24T09:47:00.299931+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.030143+00:00 (updated-by): Updated: section:notes
- 2026-12-26T12:51:59.604787+00:00 (updated-by): Updated: section:notes
- 2026-12-26T12:52:06.219193+00:00 (state-transition): State: in_progress → completed
