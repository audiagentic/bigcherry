---
id: RUM17
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-02T02:05:17.091326+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# RAD MoE model and expert-format compatibility gates for heterogeneous placement

## Description

Model/role admission and qualification of native shared execution under RUM26 (RUM19 superseded). Qwen35 IQ8R, Flash-Next W4NL64, DeepSeek IQ2_XXS; per checkpoint, projection, layout, role, arch, actual native row and TP form. Unsupported cells blocked, not global prerequisites. RUM26 owns remaining helper execution migration; RUM14 loading, RHP01 observations, RHP09 policy, RHP11 epochs, RHP12 independent qualification, RHP13 deferred ownership, RCS27 kernel oracles. Do not add IQ8R/IQ2 support to legacy Runner. Block FP8 is historical only, not a positive execution gate.

## Steps

F0 GPU-free verify actual pinned model receipts/inventory, native rad-kbench sparse skeletons and existing parser refusal evidence. F4 declare actual model metadata using matched native core/build/startup.cpp rad_tools_declare/rad_container_sources with explicit max_spec=0, mm_max_patches=0, context 2048, max_tok bands, rank/world and native provider hierarchy; save per-projection row/layout/activation/plane/geometry receipts, distinguish host available vs device candidate vs missing. Include exact Flash-Next W4 control, Qwen IQ8R TP1/TP2, DeepSeek IQ2 text/disk Engram; verify no DSpark/vision declarations. RUM14 selected real-payload tests and RUM26 shared native execution, RCS27 reference fixtures/compile only. Refuse unsupported rows/encodings, no custom runner or positive block FP8 gate. F5 review offline evidence and prepare measured admission/start/stop commands, fixed checkpoint prompts/routes and budget table. Only later lease GPU: W4 static cutover, Qwen native local and helper, DeepSeek independent text native/helper if fit, separate DSpark/vision. No forced fourth card/live moves; full model/role acceptance retained.

## Detailed Solution & Technical Design

Installed 2041.3.0 receipt: pin fe12b49a610b6b7f57f747a84369441a258fabe3, source slice 0f1438dc763c1b404af4b7a05baeddba, plan c6f243cf55914c129ebbcbb125403424. Inspect matching composed tree, not publisher WIP. All three architectures share MoeQ (qwen35_fp8.cpp:104, qwen4exp_fp8.cpp:144, deepseek41.cpp:325); existing bc_remote declare/publish/after_route/merge seam. moe_backend.h supports only W4NL64/block FP8; archs.yaml gfx1100/1201 both, gfx1030 W4 only. This is legacy inventory, not the target design. RUM19 replaces the descriptor/dispatch with native declared per-projection capabilities and actual resolver rows; never extend the legacy Runner or silently requant. Native libr4d/r4d_ds41_ggml{.inc,_layout.cpp} has IQ2_XXS/IQ1_S layouts and BF16 grouped GEMM rows; native row existence is not remote eligibility. BcMoeRemote::declare_publish/after_route currently passes BF16 plus E4M3 group-128; verify IQ8R rotated INT8 and IQ2 BF16 activation contracts, not W4 assumptions. Use native layout/relayout and RUM14 source extents; validate gu/down geometry, code/scale planes, group widths, padding and slot stride; reject incompatible destination before ownership. DeepSeek lw/MoeQ::probe refuse retired MXFP4/block FP8, so disabling speculation is a probe not proof. No grafted WIP fork; smallest generic missing seam.

RV4930 actual local RAD2 inventory: Qwen35 IQ8R/FP8 40 layers, hidden2048, intermediate512, 256 routed, top8, one shared. IQ8R routed gu/down i8 FWHT128 group128 BF16 scale; trunk group256 u8+BF16 scale2, not one format. Flash-Next 48 layers,512/top10; W4NL64 E4M3 plus f32 scale2, protected BF16. rad-info built from installed slice 0f1438dc (tool build 2e7367dd). moe_backend.h W4/blockFP8 only, worker_residency.h four-plane mask, not generic format support. Require declared plane roles/layout/activation, native rows and exact same-checkpoint oracle. DeepSeek assembled inventory is recorded in draft PR #2045; DSpark MXFP4, vision and Engram distinct; text first. Native RDNA4 rows not remote eligibility.

## Code Samples & Guidance



## Files

arch/{qwen35_fp8,qwen35moe_w8a8,qwen4exp_fp8,deepseek41}; arch/common/{rad_block_moe_q.h,bc_moe_remote_block.h}; libr4d/r4d_ds41_ggml*; native kernel ABI, RadLayout/relayout and RUM14; BC components/moe-remote/{moe_backend.h,moe_backend_test.cpp,moe_remote_gpu.h,worker_container*,worker_move_slots*}, archs.yaml and rad0002; RCS27 unit families, RAD08 quality.

## Validation

Card-free first: hash/size and rad-info inventory, all tensor roles and declared rows, native-vs-helper materialisation byte/scale/layout oracle, actual activation representation and grouped/one-row/tail formats, TP exact-once including protected/shared/draft and norm/HC combine. Wrong format, row, scale, shape or device refused before allocation/ownership; disabled handoff unchanged. GPU under lease only: native R9700 and XTX controls, constrained local tier, supported remote helper, then cross-owner only under RHP13 gate. RCS27 owns affected kernel oracle/coverage; RAD08/RHP12 quality and latency thresholds unchanged. Compare fixed checkpoint same-token logits, routes and independent reference; no cross-checkpoint KLD equivalence. No unsupported fallback or skipped row passes.

RV4930: pin checkpoint hash -> rad-info planes/offsets -> native declarations and selected row/layout/activation -> whole/rank materialisation oracle -> role-specific GPU reference. Refuse incompatible geometry/scale/plane/format before reserve. Qwen verified metadata, not serving; DeepSeek assembled since RV4930, native declaration/inference still pending; no claim of GPU compatibility.

Offline distinction: sparse skeleton metadata and rad-kbench --record seeded fixtures prove declaration/reference only; they contain no real weight data. RUM14 real source-backed selected bytes separate. Use host-only native resolver and compiled-row constraints to predict candidate device coverage; actual per-device code-object loading, kernel issue, plan and memory fit remain hardware gates. Set spec=0 and mm=0 explicitly; do not use native tool defaults that auto-declare draft/media. Include graph absence proof and projected memory charge, not parser-only success. No large full-model CPU load; bounded subsets and peak limits.

F4 declaration-only: use native rad_tools_declare(..., instances=false) or Builder::set_instances(false); no device plugin initialisation/real card discovery. Use host-only build and actual metadata; device coverage inferred from compiled rows is candidate evidence, not actual resolution on BDF. Record model/role/phase, exact graph absence of DSpark/vision, actual host rows or misses, layout/operand planes, and projected footprint. Registry is process-global; isolate each hierarchy/home. Do not require all model cells to pass before unrelated eligible W4/Qwen hardware handoff after common F5.

Mandatory regression models: exact Flash-Next HCBF16 W4NL64 checkpoint used by shipped flashnext-tp2xtx-r9700 YAML (and other existing qualified layouts only as eligible, no forced fourth GPU); Qwen3.6-35B-A3B IQ8R pinned verified 37,625,835,520-byte container. F4 world1 metadata already passed for both; TP2 device declaration/issue and full inference pending. Flash-Next H3 compare optimised legacy helper with native helper on identical owner map, topology, quantisation and power. Qwen H4a compare same-checkpoint native-local versus native-helper, fixed route replay for compute comparison and measured end-to-end cohorts for actual layouts; no legacy IQ8R control exists. Record actual row/chain per GU/down, small decode and prefill, reference and exact parity obligations, memory and latency. No claim Qwen performance based on old FP8 capture; IQ2 H4b follows RUM22. Keep vision/DSpark separate.



## Effort & Risk



## Standards

Use native declarations, ABI, row selection, layout/relayout and RCS27 families. No second registry, loader, scheduler, policy or epoch. Actual role capability and physical bytes decide eligibility. Explicit refusal for unsupported cases. No new per-step conversion without parity and measured overhead. Card-free first; GPU lease required.

## Acceptance Criteria

Per-checkpoint actual capability and native row receipts, local independent oracle before helper claim. IQ8R and IQ2 eligible helper execution uses the shared native graph delivered by RUM19 and maintained by RUM26 and RUM14 materialisation, no custom format-specific runner. Existing W4 numerical/performance baseline preserved. Retired block-FP8 weight execution refused or archived historical evidence, not required to run. Preserve live FP8 KV/activation/scale uses. DeepSeek measured peak pinned/pageable RAM, VRAM, Engram and PCIe budgets; vision/DSpark independent. Unsupported cells blocked, same-checkpoint parity, RCS27/RHP12 gates unchanged; no default changes or live migration hold lifted.



## Notes

Pinned model receipts: StillDeadcode/qwen3.6-35b-a3b-iq8r@38301fafc3e711759dfd207b995cddda874a54b9, 37625835520 bytes, SHA256 3f3dffb91b4584227b958d244846b3f951df4e5b2ae80bc60a92494056cc112e. DeepSeek bakon3/DeepSeek-V4.1-Flash-1017-IQ2XXS-vision-uncensored-rad@e5a387dadc490fbcba92bb9edc34d4993e16d02f, 278197639056 bytes, SHA256 77c5d2e021af59e374e368a8b1f05d145bb4f1a2fe6f687c64e39236b167cfb0. Six actual part names and hashes from pinned API, not stale prepare-model script. Downloads not qualified. Modified checkpoint requires same-checkpoint baseline. Engram 103 GiB within container. Retain historical FP8 evidence and the executable Flash-Next W4 control; no retired FP8 execution requirement. No 32B derivative assumption.

Owner correction: prior instructions to extend legacy backend and retain block-FP8 execution control are superseded. PR #2045 records parser-only and descriptor inventory evidence; its strict uniform pair check is temporary legacy containment, not the native format contract. Preserve actual downloaded IQ8R/IQ2 receipts and baseline W4; no custom format extension or reimplementation of native execution. RUM19 P0 owns migration, actual independent native GPU execution remains pending.

Second validation: DeepSeek verified.json confirms assembled pinned SHA256/278197639056 bytes; #2045 actual directory inventory includes six-plane IQ2 matrices and separate MXFP4 DSpark. Prior pending-download statement is historical. Native deepseek41.cpp:582-585,1551-1554 and MoeQ:786 explicitly refuse retired weight encodings; prove actual text-only declaration excludes drafter, do not infer from parser. Native libr4d/r4d_ds41_ggml.inc:135-175 provides IQ2 BF16 rows; destination-specific support not guaranteed. RUM19 static helper cutover is primary. Vision/DSpark separate from text admission, explicit unresolved cells remain; no invented claim of support.

2026-12-03 F4 status (GPU-free declaration receipts DONE for world 1; RUM17 stays open). Qwen35 IQ8R (1,326 ops), Flash-Next W4NL64 (1,538) and DeepSeek IQ2 (1,725) declared through the native startup path (rad_tools_declare and rad_container_sources, max_spec 0, mm_max_patches 0, context 2048, instances=false, fresh process each) from the sparse skeletons, all exit 0, every op and every expert op host-resolved to libavx rows (moe_gemm_q i8a8h and w4nl64a8i8h, moe_gemm_ggml iq2_xxs, router, scatter, gather, gated_quant_fp8) with weight encodings and layouts; no vision, DSpark or MTP ops. The DeepSeek ggml row exists only because the build had the ggml option on (per-build condition). BLOCKED, not faked: TP2 declaration of Qwen35 and Flash-Next fails in a host-only build (no ar_* collective ops); every DEVICE cell is not evaluated (HIP off). Correction to the first reading: the gfx11 'ggml missing' was a CMake declaration bug in libr3 (rows compiled out), fixed by #2084; the gfx1100 ggml expert and scored-router rows then passed the RUM22 lab gate on a card (docs/evidence/2026-12-03-rum22-s1-gfx11-ggml-rows). DeepSeek IQ2 helper execution is a separate item (RUM22 S2 after RUM19). F5 leased recipe exists (H3 W4 static cutover with ABBA against the installed 2041.x control, H4a IQ8R, H4b DeepSeek now unblocked by RUM22). NOT done: independent F5 review of the whole GPU-free set, any leased W4 or IQ8R cutover, matched W4 baseline.

F5 must regenerate device candidate table from actual matched compiled registry, not infer all gfx11 unsupported from libr3d source alone. Installed libr3 excludes some IQR units for libr4d-bc; libhalo has candidate native IQR rows; neither proves an eligible full routed chain on XTX. Resolve only gaps needed for W4/IQ8R now; no wholesale RCS29 migration. See performance review evidence. World1 declarations are not model execution.

2026-12-06: target set is Qwen3.8-27B, Qwen4-35B, Flash-Next and DeepSeek-V4.1-Flash IQ2 on the installed 2.5.0 release. Record per model: layout, local and remote roles, selected rows, memory fit, output quality, prefill and decode. Reuse measured cells whose contract is unchanged. Qwen4's recorded native-helper start used an experimental build, so it does not yet count.

Superseded 2026-12-13 on the RUM16 reconciliation: model/format/role eligibility is an acceptance criterion of each helper cutover in RUM26, not a second programme.

## Change Log

- 2026-12-02T02:05:17.091326+00:00 (created-by): Created by agent
- 2026-12-02T02:05:36.203031+00:00 (updated-by): Updated: section:description, section:steps
- 2026-12-02T02:06:20.345447+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:06:28.211887+00:00 (updated-by): Updated: section:files
- 2026-12-02T02:06:55.536772+00:00 (updated-by): Updated: section:validation
- 2026-12-02T02:07:03.588087+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T02:07:38.904677+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:07:46.814032+00:00 (updated-by): Updated: section:standards

## Reviews

- RV4930
- 2026-12-02T02:47:41.687842+00:00 (updated-by): Updated: section:description
- 2026-12-02T02:47:49.785301+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:47:57.755293+00:00 (updated-by): Updated: section:validation
- 2026-12-02T05:07:10.376916+00:00 (updated-by): Updated: section:description
- 2026-12-02T05:07:18.212541+00:00 (updated-by): Updated: section:steps
- 2026-12-02T05:07:26.353100+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:07:34.181390+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:09:41.411243+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T05:09:53.761384+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:00:58.264776+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:01:05.935444+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:06:09.420644+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T06:06:22.544880+00:00 (updated-by): Updated: section:validation
- 2026-12-02T06:23:06.485784+00:00 (updated-by): Updated: section:steps
- 2026-12-02T06:23:14.781077+00:00 (updated-by): Updated: section:validation
- 2026-12-02T06:48:59.729950+00:00 (updated-by): Updated: section:validation
- 2026-12-02T20:56:07.096288+00:00 (updated-by): Updated: section:notes
- 2026-12-02T21:23:56.220265+00:00 (updated-by): Updated: section:validation
- 2026-12-02T21:26:45.905564+00:00 (updated-by): Updated: section:notes

2026-12-04 (lead): offline admission fix rebased onto current main. Planner and worker admission validate every complete expert pair, both encodings and geometry before allocation or ownership; shared native encoding equality is reused and the duplicate worker scan removed (components/serving experts, moe-remote worker_shape). Evidence docs/evidence/2026-12-02-rum17-admission/README.md. No GPU qualification and no new format support; RUM17 stays open.
- 2026-12-05T23:04:05.893939+00:00 (updated-by): Updated: section:notes
- 2026-12-13T11:29:42.991038+00:00 (state-transition): State: pending → superseded
