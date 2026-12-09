---
id: ENG12
order: 0
plan: tuning-radiance-engine
state: deprecated
created-at: '2026-12-08T11:38:15.960050+00:00'
breadth: ''
skill: basic
created-by: agent
---

# Qwen4 DFlash2: native tree verification

## Description

Coordinate existing QFP43 selector work without duplicating Flash-Next. GPU comparison depends ENG11; card-free work independent.

## Steps

Audit pinned arch/common/rad_block_dflash2.h, gen_dflash_tree_bf16.hip and Qwen3.5 hybrid tree path. Wire Qwen4 tree parents/masks, rank-consistent topology, GDN, convolution, KV, HC and remote experts. Default off; reject unsupported explicit tree requests.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

Managed diagnostic packages: engines/radiance/patches/rad0103_qwen4_tree_admission and rad0104_qwen4_tree_attention; explicitly selected experiments in engines/radiance/recipes.toml only. Card-free tests: tools/tests/patch/test_rad0103_qwen4_tree_admission.py and test_rad0104_qwen4_tree_attention.py. Toy test_eng12_linear_prefix_oracle.py deleted (no production reference). No vendor files changed.

## Validation

Card-free: rad0103 pinned-source apply/replay/anchor refusal and compiled C++ admission guard; rad0104 pinned-source apply/replay/missing-anchor atomic refusal, recipe isolation and compiled extracted runtime tree refusal. Combined pytest passed 13 tests (28 other package tests skipped) plus 2 subtests, exit 0 on 2026-12-08, no GPU. A fresh pinned Radiance composition of rad0103+rad0104 configured with CMake RAD_WITH_HIP=OFF and RAD_WITH_FFMPEG=OFF, compiled upstream arch_test target (exit 0), then copied the executable off /tmp/noexec and ran qwen4exp_eng12_tree_attention_declaration_and_store: exit 0, 313 checks / 1 case. The recording builder covers dense tree declaration, KV-store-before-attention, parent operand, absent rows, QSA refusal and pre-trunk runtime refusal. No independent real-model linear-prefix oracle: deleted toy test defined its own transitions. Still required: actual model per-node logits and accepted-only GDN/conv, HC, KV, remote expert state versus independent prefix reference; rank agreement, page4 native device row and matched GPU evidence. ENG12 pending.

## Effort & Risk

High risk to commit correctness for tree branches: HC wide stream, gated delta net and convolution state, speculative KV, remote expert routing, per-rank parents and rejected-node rollback. Stage 1 deliberately changes only unsupported admission; no measured speed or GPU support.

## Standards



## Acceptance Criteria

Only accepted path commits; rejected branches never contaminate next step. Match numerical gates and independent linear outputs; document supported modes.
Stage-1 partial: diagnostic-only guard present, default production unchanged, explicit unsupported tree or overwide block refuses before state declaration, checked against pinned source with card-free C++ and replay tests. This is **not** acceptance of native tree verification.
Terminal ENG12 gate: rank-consistent parent graph and per-node logits match independent Qwen4 linear-prefix oracle; accepted-only HC, GDN/conv, KV and remote expert state survives divergence, cancellation, checkpoint cuts and mixed batches. No rejected branch contaminates next step; document all supported modes and hardware qualification separately.

## Notes

Programme: ENG11–ENG17 / RSC37. Prerequisites: card-free work independent; ENG11 required for matched hardware comparisons. Unblocks ENG13, ENG14 integration, ENG16 and RSC37. Coordinate QFP43; reuse shared tree implementation.

2026-12-08: stage 1 diagnostic admission pinned-source tests only; deleted toy synthetic prefix replay not Qwen4 proof; source audit and planned independent real-model oracle in Detailed Solution. ENG12 remains pending; no GPU or production enablement.

2026-12-08: rad0104 opt-in tree-attention declaration added with unconditional pre-trunk runtime refusal; card-free pinned-source/compiled guard tests pass. The self-referential toy oracle test was deleted and is not verification evidence. ENG12 stays pending; page4/Qwen4-specific native tree kernel and full-model oracle still needed.

2026-12-08: corrected rad0104 guard from invalid ctx->kv_layout/RAD_KVQ_NONE to the actual g.kv_dtype BF16/I8 gate; built pinned Radiance host arch_test (HIP/FFmpeg off), targeted Qwen4 ENG12 case passed 313 checks/one case/exit 0. This is graph-only evidence, not GPU or numerical parity.

## Pin and reuse boundaries

Pinned Radiance 2.6.0: `63965a4e` (engines/radiance/recipes.toml). Reuse the already selected DFlash2 lattice/selector and the common scheduler's tree contract, not a second selector, remote-expert handler, head-mirror or QFP43 Flash-Next implementation. QFP43 separately owns borrowed features and the llama.cpp selector route.

## Exact architectural gaps (pinned upstream source locations)

1. Proposal parents, token and verification masks: `libgeneric/gen_dflash_tree_bf16.hip:6-18,28-36,57-92,134` scores best-first children and writes `tok,par` (parent preceding child), but only for **draft proposals**. `arch/common/rad_block_dflash2.h:120-147,252,952-982,1536-1553` can declare `dflash_tree` plus `rad_drafter_tree`, while Qwen4's own `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:380-561` declares only the chain `dflash_tokens`, never parents, tree selector or `rad_drafter_tree`. The target must map `RadBatch::spec_parent` to the correct per-row attention mask and branch-local state, not just increase `max_spec`.
2. Rank-consistent topology: `engines/radiance/patches/rad0028_rank_consistent_block_drafts/patch.py:46-165` gathers Qwen3.5 **chain tokens** on TP ranks but explicitly excludes resolved trees. For Qwen4, every rank must agree on all node IDs, parents, ordering and accepted path before verification/commit; gathering only tokens or only on one architecture is insufficient.
3. Hybrid GDN/convolution: existing parent-aware primitives `arch/common/rad_block_gdn_q.h:134,821` are activated by Qwen3.5 `arch/qwen35_fp8/qwen35_fp8.cpp:1262-1269,1302,1338-1339` with `lay.gdn.tree`, `op_cr_tree`; Qwen4's `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1639-1642` binds state and conv KV groups and declares ordinary `GdnQ` without tree flag or proof that per-parent convolution history, recurrent state and checkpoint cuts commit along only accepted ancestry.
4. Attention and KV: `arch/common/rad_block_attn_gated_q.h:149,1151` has `attn_paged_tree`, but Qwen4 does not select it. Its separate `kv_full`, `kv_state`, `kv_conv` (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:979-1023`) need branch-wise page/slot addressing, write visibility, accepted-prefix commit, rejected-branch invalidation, cancellation and mixed-batch sequence isolation; no proof exists.
5. Hyper-connection (HC) and remote experts: wide HC stream and contracted taps (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:618-631,1327-1333,1388,1444-1530,1751-1766,2287-2394`) are recurrent residual values. Parent-aware HC read/write, PLE, output mixer and partial reductions must consume the **same ancestor prefix**, and reject siblings without leaking wide-stream, staging or pending reduction state. Expert router, shared/routed MoE and remote expert handoff (`arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1660-1718`, existing `rad0002`) must see the correct node's routed inputs, aligned replies and accepted-only advancement.
6. Engine admission and commit: `arch/qwen4exp_fp8/qwen4exp_fp8.cpp:2021-2022,2494-2514` declares chain drafter and probes draft depth but does not advertise `tree_pays`; `core/engine_bringup.cpp:1715` only asks for trees when the probe supports it. Core `core/sched/batch.h:44`, `core/sched/scheduler.cpp:841,3243`, `core/sched/advance.h:38,67,180`, `core/sample/accept.h:41` already carry parents, accept ancestors and commit; Qwen4 currently lacks the corresponding per-layer state model and no actual parity proof. An explicit unsupported tree request must never silently become a chain.

## Stage 1 (this slice), fail-closed diagnostic

`rad0103_qwen4_tree_admission` is managed, diagnostic and selectable only via `experiment.qwen4-tree-admission`; not in serving-core. At start of Qwen4 declaration, reject `ctx->draft_tree` or DFlash2 `max_spec >= trained block_size` with `RAD_E_UNSUPPORTED` before any graph/KV/state declaration. Default chain unchanged, no numerical or tuning constants, no kernel, selector or scheduler fork. The engine's current Qwen4 probe does not advertise tree selection, so this guard is a safety proof/future gate, not active tree verification.

## Subsequent design: strict admission then independent linear-prefix oracle

Extend the **existing** common DFlash2 tree declaration and Qwen4 graph with parent-consistent topological proposal across ranks. For every node `j`, construct independent linear reference `anchor + ancestors(j) + token(j)` from the **same committed state**; run one ordinary Qwen4 forward per prefix (not the tree executor) to record per-node logits and exact typed GDN recurrent/conv buffers, full-attention KV, HC residual/mixer/PLE, routed/remote expert inputs/outputs and accepted state. Compare with tree verifier per-node outputs using a recorded, independently justified precision tolerance (bitwise where buffers permit), and verify committed state matches **only accepted ancestry** after greedy divergence. Use branch-order permutation, invalid-parent/root, mixed-batch, cancellation/retry, checkpoint cuts, rank/tensor-parallel agreement and remote-expert delay/failure negative controls. Include real composed plugin declarations/host graph tests before GPU activation; hardware evidence and ENG11 matched comparisons only after deterministic reference parity. No speed/acceptance claim from synthetic fixtures.

Gates: fail loud for any unsupported width, missing per-layer tree row or unagreed topology; no fallback under explicit tree; pin/patch replay and no default path drift; numerical per-node and accepted-path state comparison before opt-in promotion. Keep ENG12 pending until that gate passes.

## Change Log

- 2026-12-08T11:38:15.960050+00:00 (created-by): Created by agent
- 2026-12-08T11:44:41.517540+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9827
- 2026-12-08T12:00:56.872697+00:00 (updated-by): Updated: section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-08T13:03:54.772820+00:00 (updated-by): Updated: section:files, section:validation, section:notes
- 2026-12-08T13:12:25.778278+00:00 (updated-by): Updated: section:notes, section:validation
- 2026-12-09T05:54:08.980524+00:00 (state-transition): State: pending → deprecated
