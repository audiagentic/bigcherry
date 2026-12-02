---
id: RUM19
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T05:03:46.747290+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P0
---

# Migrate remote expert helpers to shared native Radiance execution

## Description

Owner correction 2026-12-02: helpers must execute native Radiance expert graphs, not maintain a parallel expert implementation. RUM19 is the P0 migration delivery item under master RUM16. One source of truth for expert encodings, operator declarations, activation preparation, layout/materialisation, kernel resolution and execution. Both native engine and helper consume it; engine upgrades automatically flow to helpers after matched-bundle admission; shared kernel improvements benefit both eligible roles. BC owns transport, topology, queues, ownership and exactly-once integration only. RUM14 owns native loader seam; RUM17 owns model/role qualification. No second engine implementation, model parser, format registry, dispatch table or allocator. No new format in legacy Runner; temporary compatibility solely to protect qualified baseline and rollback.

## Steps

F0 freeze current matched release, exact Flash-Next W4 and Qwen35 IQ8R identities, baseline and kernel/transport preservation register. F1 BF16 slice done; complete part C native quantised routed issue W4/IQ8R, mixed classes and local/helper result slots. F2 host selected loader done; integrate actual device destination, native readiness and ownership in F3. F2s early spike recorded FAIL at M129; isolate/fix native gather/view bounds, add regression offline, rerun under short lead-scheduled lease (only risk-spike exception; no qualification). F3 complete expected-route completeness, ticket/event done_sequence, empty/split chunks, cancellation, exit/restart, exact TP merge, generic operand readiness, matched rad_core worker build and bundle. F4 per-cell native declaration/compile/row evidence; F5 independent review and refresh leased recipe. H3 W4 static cutover vs optimised legacy control; H4a Qwen35 IQ8R local vs native helper and both-role row parity. H5 retire duplicate executor only after kernel/transport preservation register and RHP12 gates pass. H6 matched-upgrade and shared-kernel proof. IQ2 text delivery H4b belongs to RUM22 after RUM19; RUM17 retains its qualification. No GPU before F5 except authorised F2s confirmation; no live moves or broad refactors.

## Detailed Solution & Technical Design

Current duplication: arch/common/rad_block_moe_q.h MoeQ::format_of/declare/pass (native format, per-projection dtype, a_group, BF16/GGML/INT8, GatedQuant and native moe_gemm_q); helper experts.cpp/moe_backend.h, moe_remote_gpu.h Runner::set_weight_format/find/plan_weight/load/launch construct their own descriptors, select w4/fp8 rows by name, prepare planes and issue independently. bc_moe_remote_block.h:89 declare_publish forces group128 E4M3 even when local rotated INT8, adding conversion. archs.yaml stale block FP8 capability. Native Builder::finish, Program, Ctx::issue and host_experts_test.cpp already exercise native block declarations, but standalone GPU expert context not yet proven. Establish a native routed-expert subgraph with external route subset, full-width local weights and per-projection declared format; use native context/registry, not a second manually issued sequence. Leave engine router/shared/protected/norm/HC and TP combine where they belong. No full-engine replication, extra route selection or duplicate contribution. Keep legacy baseline matched and inert rollback until RHP12 passes.

Second native validation at upstream fe12b49a6 (ABI46), installed ABI47: public ABI only kernel/arch/quant plugins; rad_core static, not installed SDK (CMakeLists.txt:364-371). Native tool hosts whole-archive rad_core (tools/CMakeLists.txt:24). tests/host_experts_test.cpp:200-210 declares native MoeQ, not executes; tests/runtime_test.cpp:257-281 runs Ctx::init/run_step with externally supplied step body and recording disabled. Start with those precedents, actual Registry row/layout resolution not fake fixture rows. MoeQ pass:2190-2265 routes/scatters, rotates activations, prefetches, issues table GEMMs; 2380 onward gather/TP/add. Extract shared routed declaration/issue boundaries, preserve native row ordering and mixed classes, leave router/shared/protected/HC/TP integration in engine. CtxDesc.record_passes=false until external request/route/epoch identity covered; native AQL RadStream is not hipStream_t, use rad_event_record/wait/query and native device allocations. Prove bounded lane/ticket completion and buffers across IPC, exact old-reader drain, no extra synchronization. Native loader plan_container_weight/sweep_container are static, RUM14 owns shared selected seam. Native public ABI has no external owner plugin, keep narrow rad0002 integration; no new public ABI unless actual H1 gap requires review.

Third review (RV4938): moe-remote/CMakeLists.txt currently configures out of tree with CXX/HIP and find_package(radiance), links r3_moe_worker to radiance::abi, not rad_core. runtime_bundle.py:125-190 builds engine then components using installed runtime-prefix and engine_source/targets substitutions; it does not export rad_core as a public package. F1 must prove a native CMake-host target with whole-archive rad_core and ENABLE_EXPORTS (tools/CMakeLists.txt), transitive dependencies and exact composed-source identity. Prefer build in existing native graph via minimal managed source/build seam; engine.toml repo-paths/build-inputs precedent recorder/kv-cache. Do not copy archive objects, hand-link private symbols, invent stable core SDK or compile a second independent core. Preserve existing helpers/r3_moe_worker output and libr3moe transport contract; F3 integrate component staging once F1 works. Test build/cache invalidation, exact SDK/compiler/ABI, DSO load and duplicate output refusal via existing bundle machinery. No broad build redesign.

Performance preservation is a first-class migration requirement. F0 deletion-impact register is not performance equivalence. Enumerate actual legacy Runner::select_gemv/launch_gemv and rad46_rows_form winners per ISA/projection, W4H2 small/multi-row through <=32 token window, accurate W4 outputlane/quaddpp/rowlane, grouped GEMM/down tile, sparse activation, lane quant, fused route prep, vector IO, chunked reduce and prequeued lanes. For each record baseline code/row/settings, real route histogram/bands, operands/layout, launch count/bytes, native successor or port into a shared native provider. Keep genuine transport optimisations outside compute. W4H2 consumes E4M3 activations; native W4 INT8 path may differ, so do not blindly transplant or force legacy E4M3. Compare equivalent whole chains incl conversions and gather. Preserve gemv_geometry.h native bc-gfx12 consumer; no second dispatch table. Native-first is NOT stock-only. Retain/port proven faster kernels into native rows with resolver constraints and independent oracles, accessible by engine and helper; archive losers/obsolete block-FP8 after consumer audit, not by name.

## Code Samples & Guidance



## Files

Native core/build/rad_build.h, core/rad_core.h, core/runtime/ctx.h, issue.cpp, Registry/resolver, arch/common/rad_block_moe_q.h, GatedQuant/ActQ, tests/host_experts_test.cpp. RUM14 engine_bringup. BC moe-remote/{moe_remote_gpu.h,moe_backend.h,moe_lane*,worker_residency*,worker_move_slots*,r3_moe_worker.cpp,moe_remote_shm.h,moe_mailbox_ops.hip}, serving/experts.{h,cpp}, archs.yaml; rad0002, rad0012, rad0046, native kernel providers.

## Validation

Card-free native declaration and row/operand/layout receipts; per-arch capability refusal before reserve, draft/shared/protected exclusion, RUM14 weight oracle. GPU: same-checkpoint, same-ISA identity where required, RCS27 independent row oracle, TP exactly-once, paired frozen-map and mixed-row prefill/decode, queue concurrency, resource peaks and cancellation. RHP12 strict existing gates and rollback. Two matched compositions prove a changed native row or supported encoding is consumed by both roles without a helper mapping; one shared kernel improvement exercises both roles.

F1 test matrix: real native libref/libavx eligible row selection, M=1/2/8/16/64 and tail, empty route, mixed expert classes, GU/down group/shape, external route IDs and weights, protected/shared/draft exclusions, local vs helper result slots, repeat changed routes (recording disabled), missing row refusal before reserve. Use native tests/host_experts_test.cpp and runtime_test.cpp, core/build/startup.{h,cpp} rad_tools_declare/rad_container_sources (not another parser). Host reference equality is not device parity. F3 reuse mailbox_completion, owner_generation, generation_close, combine_epoch/pool, hook identity/retire, admission_ledger, moe_shm and segment_version tests; add actual CPU native context transport red/green tests, no fake positive result. Replay delayed/stale ticket, cancellation, duplicate/missing route, empty/split chunks, worker exit and repeated restart. Compile matched HIP targets without running them; report compiler/ABI, symbols, row/schema and unsupported bands. CPU stream tests do not prove AQL IPC or performance. No runtime-device entry until F5 review.

F1 boundary: use bounded synthetic weights bound to actual native Program handles to exercise real reference execution; selected checkpoint payload materialisation is F2, not a prerequisite to F1. Prefer plain BF16 smallest native proof, then actual W4 native reference forms. libref/ref_registry.cpp:3322 has codebook moe_gemm_q; host_experts_test.cpp may skip missing gated_had_quant_i8g, and IQ2 host row depends on REF_HAVE_GGML. Validate actual rows and declared fallback chains; BF16-only proof never qualifies W4/IQ8R/IQ2. rad_tools_declare invokes the whole architecture plugin; for helper-only use native Builder and the SAME extracted routed declarations, not full model graph. F4 metadata-only calls instances=false (startup.h:131-137), never initialize GPU rows; actual F1 issue needs initialized host rows. Registry plugin set is process-global (startup.cpp:248 onward), so fresh process per hierarchy/home for reproducible comparisons.

## Effort & Risk

High coupling: native MoeQ mixes route/scatter, weight tables, shared/protected branches, TP/norm/HC, row policy and expert issue. The proof must isolate external routed compute without altering arithmetic/order or forcing whole-engine replication, and preserve prequeued lanes and memory residency. If native standalone execution cannot be expressed, design the smallest core-owned reusable declaration/issue seam; stop for review before creating another executor.

## Standards

Mandatory native-first reuse: move and delete rather than copy. Model and format changes live in shared native declarations/providers. Helper kernel improvements registered in those providers and available to eligible engine roles. Transport-specific operations retained only for transport semantics. Native physical allocators and existing epoch remain authoritative. Minimal reviewed upstream seam if essential, no new model-specific backend or duplicate ABI. Preserve existing release carry and owner holds.

## Acceptance Criteria

RUM19 migration closes only when Flash-Next W4 and Qwen35 IQ8R eligible static cells pass, actual helper uses matched native graph/runtime/loader, every active legacy optimisation is accounted for in a reviewed preservation register, and H5/H6 gates pass. IQ2-specific enablement and fit are RUM22/RUM17, not a circular prerequisite for RUM19. No legacy executor deletion until measured optimised W4 baseline parity, required row/chain comparisons and transport overhead evidence. Missing native fast row is an implementation blocker, not permission to accept slower generic fallback. Preserve RHP12 exact thresholds; same checkpoint and topology, no mixing legacy FP8 35B measurements with IQ8R. F2s tail correctness and missing-route completeness must pass before H3. No fixed four-plane readiness assumption, no unproved GPU release/acquire. Legacy rollback is matched older bundle, not a second active compute path.

Preserve native per-projection layout/activation and actual provider capability before reserve, exact-once tickets and epochs, no active forced FP8 conversion or independent format allowlist. Retire obsolete block-FP8 weight claims only after consumer audit; preserve live FP8 KV/scale/activation and surviving provider consumers. Live adaptive moves off, RHP13 held. Unsupported cells explicitly BLOCKED, not qualified. H6 two matched compositions and one shared kernel change exercised by eligible engine and helper, no separate mapping.

## Notes

PR #2045 is a legacy offline preflight correction, not migration completion; review against H0, retain evidence, no format extensions. IQ8R and IQ2 verified downloads and parser-only checks. FP8 historical file not a required execution target. RUM19 gates all new remote formats and final helper migration; offline work and existing baseline tests can proceed independently.

Migration of the compute architecture is mandatory; lack of an eligible DeepSeek/RDNA2 native row blocks only that cell, not Qwen or W4 cutover. Do not bypass RHP12 or declare a refused cell qualified. Engine upgrades propagate native functionality through the matched rebuilt bundle, not mixed-version ABI loading. Actual row selection may differ by architecture and shape.

F5 ordering clarification: common F1/F2/F3 implementation and static safety review required before any GPU work. F4/F5 model-cell receipts may complete independently; missing DeepSeek/other ISA row is BLOCKED for that cell, not a global dependency for otherwise eligible W4/Qwen. No GPU before common F5 gate or for an unreviewed cell. Host reference, compile-only, static transport and device qualification evidence remain separate. Keep matched old worker bundle rollback until device parity.

2026-12-02 plan adjustment (owner direction: reshape order and detail while the objective is met; early tests allowed). (1) F1 slice 1 is a bounded proof of the bare BF16 external-route arm on the host (libref bit-exact, libavx within a derived bound, mutation-sensitive); it is not the whole engine or helper graph. F1 part C (quantised routed host issue on the libavx rows moe_gemm_q i8a8h and w4nl64a8i8h, gated_quant_fp8, which the F4 declaration receipts show resolve on host) and the mixed-class and local-versus-helper result-slot cells move to part C and F3. (2) New step F2s, an early leased spike on ONE card after F1 is accepted and F2 is reviewed: a standalone process creates a native Ctx on the device backend with a synthetic routed-expert Program, runs one routed step with external routes, and compares with the host oracle; it records the native stream and event behaviour, the in-place gather (y==x) and the done_sequence release the retained join waits on (lane_publish_done, moe_lane_reduce.h:158). Short lease on one card, XTX power untouched, R9700 at standard voltage; production is stopped only for the window and the lead schedules it. (3) F5 stays the review gate before the W4 and IQ8R cutovers; F2s is a risk spike and qualifies nothing. (4) DeepSeek IQ2 is fitted in VRAM and RAM with a very small SSD tier (owner decision), not blocked.

2026-12-02 corrections after an independent read of the plans (local-model librarian plus reviewer, checked against the source). (a) Identity: the installed release is now bc-radiance-2041.6.1 (archive 2238f491, same archive as 2041.6.0; source slice 6e821a3b, ABI 47, pin fe12b49a610b); statements in RUM16 RV4934 and RUM17 that name 2041.3.0 / slice 0f1438dc / plan c6f243cf describe the earlier baseline and are superseded for identity purposes; the W4 measured baseline is still pending a matched 2041.x leased A/B. (b) 'No GPU during F0-F5' now has one stated exception: the early single-card spike F2s, scheduled by the lead, qualifying nothing. (c) The F1 test matrix in Validation is split: slice 1 (bare BF16 external-route arm, libref strict, libavx receipt) is done and shipped as the experimental patch rad0091; mixed expert classes, local-versus-helper result slots and the quantised routed arm (libavx rows moe_gemm_q i8a8h and w4nl64a8i8h, gated_quant_fp8, which the F4 declaration receipts show resolve on host) are part C; delayed/stale ticket, cancellation, worker exit and the done_sequence release after the native gather (lane_publish_done, moe_lane_reduce.h:158, with the RAD20 park limit) are F3. (d) Stage labels used by RUM16 and RUM14 and defined only in docs/evidence/2026-12-02-helper-first-review/README.md line 28: H0 frozen baseline and deletion register, H1 native expert-only host proof, H2 selected native materialisation and transport, H3 static W4 cutover, H4 IQ8R then DeepSeek IQ2, H5 remove the active duplicate executor, loader and format mapping, H6 matched upgrade and shared-kernel proof. (e) F0 Runner register: 13 helper members in 8 grouped rows (not 9); the deletion-impact register is in the F0/F1 evidence page; gemv_geometry.h has a production consumer in bc-gfx12 and must be kept or relocated. (f) F2 audit result: no existing selected-subset loader entry point; the production load is not transactional; F2 adds one shared core function around the existing planner, pool and sweep used by load, refill and the selected batch.

2026-12-03 F2s result (early single-card spike, qualifies nothing; evidence docs/evidence/2026-12-03-rum19-f2s-device-spike). A standalone process created a native Ctx on the device backend (one gfx1100 card) with the bare BF16 routed-expert program of the F1 test, resolved all five ops to libr3d device rows, used native AQL events (no hipStream_t cast), kept y==x, and ran 20 create/run/destroy cycles with live arena bytes back to baseline; 2,000 of 2,180 cells match the host oracle exactly. The only failing size is M=129 (180 of 240 cells, always one wrong row, row 128): the final one-row tail after two full 64-row passes. Leading candidate by source reading, still inference: the gather kernel launches the band's M token blocks and never bounds M by the sliced output view (r3d_moe_gather.hip:118,148), so the tail writes past the 129-row buffers; sizes below 129 hide the overrun inside the allocation. F3 implication: helper and result slots must be sized to the band height or the gather bounded by the view. done_sequence release (lane_publish_done) is untested by this spike. F3 slice 1 (host contract tests, PR #2083) covers the completion gate, delayed tickets and cancellation; duplicate and missing route handling needs the mark and merge state machine extracted first.

2026-12-03 slice status. F0 draft; F1 slice 1 shipped (rad0091, receipt of record 202 checks over 4 cases; bare BF16 external-route arm; libref strict, libavx non-gating); F2 host level shipped (rad0092; see RUM14); F2s run (see the F2s note and docs/evidence/2026-12-03-rum19-f2s-device-spike); F3 slice 1 merged (#2083: three host contract tests, 155 checks, completion gate and park limit, delayed or stale tickets, cancellation; the kernel's publish gate now calls the tested predicate lane_publish_contract.h); F3 slice 2 (route contract seam: bounds, weight check, first-mark, merge source selection, with a serial CAS model and mutation reds) is built and in compile-equivalence and independent review. FINDING from the F3 scoping: production has NO missing-route completeness check (the engine-side mark kernel marks each route with a compare-and-swap and traps on a duplicate, but nothing verifies that every expected route arrived). So 'missing route' cannot be proved by tests of existing code; it is carried into the native design as a requirement (an independent expected-route set at the retained native boundary, or a parity path) and stays OPEN for F3 acceptance. Also open: empty and split chunks, worker exit and repeated restart, exact merge, the gather band-height overrun at the final tail (F2s), done_sequence release on a device, native context integration, F5 independent review of the whole GPU-free set, then H3 to H6. Working rule from the owner (2026-12-03): every slice gets an independent GPT review before it is called done, and these notes are updated as each slice lands.

2026-12-03 performance review supersedes previous broad F1/F2 completion wording: BF16 and host loader only; F3 slices not native worker integration. H3/H4a model tests mandatory. H4b IQ2 owner RUM22 after RUM19. Earlier statement DeepSeek is not blocked means a requested target, not admitted fit. F5 scratch recipe superseded where stale by docs/evidence/2026-12-03-native-helper-performance-review/README.md; refresh exact runtime commands before lease. No GPU or source change in this planning review.

## Change Log

- 2026-12-02T05:03:46.747290+00:00 (created-by): Created by agent
- 2026-12-02T05:04:35.433232+00:00 (updated-by): Updated: section:description
- 2026-12-02T05:04:43.576407+00:00 (updated-by): Updated: section:steps
- 2026-12-02T05:04:51.455272+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T05:05:15.050382+00:00 (updated-by): Updated: section:validation
- 2026-12-02T05:05:23.114672+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:05:31.536319+00:00 (updated-by): Updated: section:files
- 2026-12-02T05:05:39.418113+00:00 (updated-by): Updated: section:standards
- 2026-12-02T05:05:47.305786+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:11:13.403746+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:11:21.350784+00:00 (updated-by): Updated: section:effort_risk
- 2026-12-02T06:00:33.161534+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:00:42.560648+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:00:50.482343+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T06:22:34.824478+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:22:42.593177+00:00 (updated-by): Updated: section:validation

## Reviews

- RV4937
- 2026-12-02T06:48:25.979593+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:48:34.422576+00:00 (updated-by): Updated: section:validation
- 2026-12-02T06:48:42.388964+00:00 (updated-by): Updated: section:notes
- RV4938
- 2026-12-02T10:54:49.292922+00:00 (updated-by): Updated: section:notes
- 2026-12-02T11:40:25.533163+00:00 (updated-by): Updated: section:notes
- 2026-12-02T18:44:20.823131+00:00 (updated-by): Updated: section:notes
- 2026-12-02T20:56:27.260588+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:23:33.020091+00:00 (updated-by): Updated: section:steps
- 2026-12-02T21:23:40.792234+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T21:23:48.196723+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T21:26:06.989790+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T21:26:14.859128+00:00 (updated-by): Updated: section:notes
- RV4939
