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

Independent model/role admission for consolidated Radiance placement. Admit each actual RAD checkpoint, encoding/layout, role, GPU architecture, selected native row and TP form before using that cell. Unsupported cells blocked, not programme-wide prerequisites. RUM14 owns loading, RHP01 observations, RHP09 policy, RHP11 migration, RHP12 qualification, RHP13 deferred cross-owner actuation, RCS27 kernel oracles. No new release gate, duplicate registry/loader or architecture-specific mover. DeepSeek does not block Qwen or existing W4/FP8 qualification.

## Steps

A inventory pinned model revisions, hashes, exact container metadata and planes, declared graph, row/format/TP/phase/provider capability. B local Qwen35 IQ8R static serving with FP8 control; prove reference and actual rows on gfx1100/gfx1201, then deliberately constrained pools. C Flash-Next retained W4NL64 baseline and qualified helper layouts; no forced fourth card. D extend only missing native/remote IQ8R backend capability; card-free weight/activation/scale/row oracle and RCS27 affected GPU rows. E DeepSeek text-only, speculation off, compatible core on R9700/TP2 only if admitted, disk Engram; inspect actual DSpark/vision and unsupported tensors. F IQ2_XXS remote whole expert support only after native parity, then RDNA3 and conditional RDNA2, vision and drafter independent. G RHP12 static/frozen/moving qualification per checkpoint and format.

## Detailed Solution & Technical Design

Installed 2041.3.0 receipt: pin fe12b49a610b6b7f57f747a84369441a258fabe3, source slice 0f1438dc763c1b404af4b7a05baeddba, plan c6f243cf55914c129ebbcbb125403424. Inspect matching composed tree, not publisher WIP. All three architectures share MoeQ (qwen35_fp8.cpp:104, qwen4exp_fp8.cpp:144, deepseek41.cpp:325); existing bc_remote declare/publish/after_route/merge seam. moe_backend.h supports only W4NL64/block FP8; archs.yaml gfx1100/1201 both, gfx1030 W4 only. Extend descriptor/probe/actual row capability, never select unsupported owner or silently requant. Native libr4d/r4d_ds41_ggml{.inc,_layout.cpp} has IQ2_XXS/IQ1_S layouts and BF16 grouped GEMM rows; native row existence is not remote eligibility. BcMoeRemote::declare_publish/after_route currently passes BF16 plus E4M3 group-128; verify IQ8R rotated INT8 and IQ2 BF16 activation contracts, not W4 assumptions. Use native layout/relayout and RUM14 source extents; validate gu/down geometry, code/scale planes, group widths, padding and slot stride; reject incompatible destination before ownership. DeepSeek lw/MoeQ::probe refuse retired MXFP4/block FP8, so disabling speculation is a probe not proof. No grafted WIP fork; smallest generic missing seam.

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

Per-checkpoint capability table with source/ABI/container hash and selected row/kernel evidence, supported/unsupported roles and reasons; one native local baseline before any remote claim. IQ8R and IQ2 remote require actual backend support and parity, not extension label alone. No guessed geometry, static literals or additional architecture-specific mover. Preserve current FP8/W4 paths. DeepSeek Engram disk/host plan within measured peak pinned/pageable RAM, VRAM and link budgets, no automatic fourth card, no requirement to run vision/DSpark to qualify text. Unsupported cells explicitly blocked; no default changes or live-migration hold lifted.

## Notes

Pinned model receipts: StillDeadcode/qwen3.6-35b-a3b-iq8r@38301fafc3e711759dfd207b995cddda874a54b9, 37625835520 bytes, SHA256 3f3dffb91b4584227b958d244846b3f951df4e5b2ae80bc60a92494056cc112e. DeepSeek bakon3/DeepSeek-V4.1-Flash-1017-IQ2XXS-vision-uncensored-rad@e5a387dadc490fbcba92bb9edc34d4993e16d02f, 278197639056 bytes, SHA256 77c5d2e021af59e374e368a8b1f05d145bb4f1a2fe6f687c64e39236b167cfb0. Six actual part names and hashes from pinned API, not stale prepare-model script. Downloads not qualified. Modified checkpoint requires same-checkpoint baseline. Engram 103 GiB within container. Retain FP8/Flash-Next controls. No 32B derivative assumption.

2026-12-02 execution checkpoint (RV4935): both pinned downloads verified; actual five-container metadata and complete pair inventory in docs/evidence/2026-12-02-rum17-admission/README.md. Four managed parser preflights pass (Qwen IQ8R TP1/TP2, FP8 TP1, DeepSeek text-only disk Engram). Shared backend now validates all present pairs and refuses incompatible/partial pairs before ownership or GPU weight setup, using native rad_enc_equal; existing W4/FP8 descriptors unchanged, new formats still refused. Red/green ownership test and gfx1201 HIP syntax-only pass. GPU lease held by RSC30; native graph/row, actual baseline, resource measurements, IQ8R/IQ2 provider implementations and RHP12 qualification remain pending. No model runtime or plan completion claim.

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
- RV4935
- 2026-12-02T04:50:04.386724+00:00 (updated-by): Updated: section:notes
