---
id: RUM17
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T02:05:17.091326+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# RAD MoE model and expert-format compatibility gates for heterogeneous placement

## Description

Model/role admission and qualification of native shared execution under RUM19. Qwen35 IQ8R, Flash-Next W4NL64, DeepSeek IQ2_XXS; per checkpoint, projection, layout, role, arch, actual native row and TP form. Unsupported cells blocked, not global prerequisites. RUM19 owns helper execution migration; RUM14 loading, RHP01 observations, RHP09 policy, RHP11 epochs, RHP12 independent qualification, RHP13 deferred ownership, RCS27 kernel oracles. Do not add IQ8R/IQ2 support to legacy Runner. Block FP8 is historical only, not a positive execution gate.

## Steps

A inventory pinned RAD hashes, actual planes and native declarations (retain completed offline results from #2045). B native Qwen35 IQ8R static serving, actual rows and independent same-checkpoint reference on gfx1100/gfx1201, then constrained pools. C Flash-Next W4 current native and qualified helper baseline. D RUM19 H1-H3 shared native execution and RUM14 materialiser; then IQ8R role qualification through shared native rows (RCS27). E DeepSeek text-only, no speculation, disk Engram and measured admission on eligible native devices. F qualify IQ2 on shared native helper, RDNA3 and conditional RDNA2 only if native capability, separate DSpark/vision. G RHP12 static/frozen/moving qualification; remove legacy block-FP8 weight claims via RUM19. No obsolete FP8 positive control, new helper format switch, forced fourth card or adaptive enablement.

## Detailed Solution & Technical Design

Installed 2041.3.0 receipt: pin fe12b49a610b6b7f57f747a84369441a258fabe3, source slice 0f1438dc763c1b404af4b7a05baeddba, plan c6f243cf55914c129ebbcbb125403424. Inspect matching composed tree, not publisher WIP. All three architectures share MoeQ (qwen35_fp8.cpp:104, qwen4exp_fp8.cpp:144, deepseek41.cpp:325); existing bc_remote declare/publish/after_route/merge seam. moe_backend.h supports only W4NL64/block FP8; archs.yaml gfx1100/1201 both, gfx1030 W4 only. This is legacy inventory, not the target design. RUM19 replaces the descriptor/dispatch with native declared per-projection capabilities and actual resolver rows; never extend the legacy Runner or silently requant. Native libr4d/r4d_ds41_ggml{.inc,_layout.cpp} has IQ2_XXS/IQ1_S layouts and BF16 grouped GEMM rows; native row existence is not remote eligibility. BcMoeRemote::declare_publish/after_route currently passes BF16 plus E4M3 group-128; verify IQ8R rotated INT8 and IQ2 BF16 activation contracts, not W4 assumptions. Use native layout/relayout and RUM14 source extents; validate gu/down geometry, code/scale planes, group widths, padding and slot stride; reject incompatible destination before ownership. DeepSeek lw/MoeQ::probe refuse retired MXFP4/block FP8, so disabling speculation is a probe not proof. No grafted WIP fork; smallest generic missing seam.

RV4930 actual local RAD2 inventory: Qwen35 IQ8R/FP8 40 layers, hidden2048, intermediate512, 256 routed, top8, one shared. IQ8R routed gu/down i8 FWHT128 group128 BF16 scale; trunk group256 u8+BF16 scale2, not one format. Flash-Next 48 layers,512/top10; W4NL64 E4M3 plus f32 scale2, protected BF16. rad-info built from installed slice 0f1438dc (tool build 2e7367dd). moe_backend.h W4/blockFP8 only, worker_residency.h four-plane mask, not generic format support. Require declared plane roles/layout/activation, native rows and exact same-checkpoint oracle. DeepSeek actual assembled inventory pending; DSpark MXFP4, vision and Engram distinct; text first. Native RDNA4 rows not remote eligibility.

## Code Samples & Guidance



## Files

arch/{qwen35_fp8,qwen35moe_w8a8,qwen4exp_fp8,deepseek41}; arch/common/{rad_block_moe_q.h,bc_moe_remote_block.h}; libr4d/r4d_ds41_ggml*; native kernel ABI, RadLayout/relayout and RUM14; BC components/moe-remote/{moe_backend.h,moe_backend_test.cpp,moe_remote_gpu.h,worker_container*,worker_move_slots*}, archs.yaml and rad0002; RCS27 unit families, RAD08 quality.

## Validation

Card-free first: hash/size and rad-info inventory, all tensor roles and declared rows, native-vs-helper materialisation byte/scale/layout oracle, actual activation representation and grouped/one-row/tail formats, TP exact-once including protected/shared/draft and norm/HC combine. Wrong format, row, scale, shape or device refused before allocation/ownership; disabled handoff unchanged. GPU under lease only: native R9700 and XTX controls, constrained local tier, supported remote helper, then cross-owner only under RHP13 gate. RCS27 owns affected kernel oracle/coverage; RAD08/RHP12 quality and latency thresholds unchanged. Compare fixed checkpoint same-token logits, routes and independent reference; no cross-checkpoint KLD equivalence. No unsupported fallback or skipped row passes.

RV4930: pin checkpoint hash -> rad-info planes/offsets -> native declarations and selected row/layout/activation -> whole/rank materialisation oracle -> role-specific GPU reference. Refuse incompatible geometry/scale/plane/format before reserve. Qwen verified metadata, not serving; DeepSeek not assembled at review; no claim of GPU compatibility.

## Effort & Risk



## Standards

Use native declarations, ABI, row selection, layout/relayout and RCS27 families. No second registry, loader, scheduler, policy or epoch. Actual role capability and physical bytes decide eligibility. Explicit refusal for unsupported cases. No new per-step conversion without parity and measured overhead. Card-free first; GPU lease required.

## Acceptance Criteria

Per-checkpoint actual capability and native row receipts, local independent oracle before helper claim. IQ8R and IQ2 eligible helper execution uses RUM19 shared native graph and RUM14 materialisation, no custom format-specific runner. Existing W4 numerical/performance baseline preserved. Retired block-FP8 weight execution refused or archived historical evidence, not required to run. Preserve live FP8 KV/activation/scale uses. DeepSeek measured peak pinned/pageable RAM, VRAM, Engram and PCIe budgets; vision/DSpark independent. Unsupported cells blocked, same-checkpoint parity, RCS27/RHP12 gates unchanged; no default changes or live migration hold lifted.

## Notes

Pinned model receipts: StillDeadcode/qwen3.6-35b-a3b-iq8r@38301fafc3e711759dfd207b995cddda874a54b9, 37625835520 bytes, SHA256 3f3dffb91b4584227b958d244846b3f951df4e5b2ae80bc60a92494056cc112e. DeepSeek bakon3/DeepSeek-V4.1-Flash-1017-IQ2XXS-vision-uncensored-rad@e5a387dadc490fbcba92bb9edc34d4993e16d02f, 278197639056 bytes, SHA256 77c5d2e021af59e374e368a8b1f05d145bb4f1a2fe6f687c64e39236b167cfb0. Six actual part names and hashes from pinned API, not stale prepare-model script. Downloads not qualified. Modified checkpoint requires same-checkpoint baseline. Engram 103 GiB within container. Retain historical FP8 evidence and the executable Flash-Next W4 control; no retired FP8 execution requirement. No 32B derivative assumption.

Owner correction: prior instructions to extend legacy backend and retain block-FP8 execution control are superseded. PR #2045 records parser-only and descriptor inventory evidence; its strict uniform pair check is temporary legacy containment, not the native format contract. Preserve actual downloaded IQ8R/IQ2 receipts and baseline W4; no custom format extension or reimplementation of native execution. RUM19 P0 owns migration, actual independent native GPU execution remains pending.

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
