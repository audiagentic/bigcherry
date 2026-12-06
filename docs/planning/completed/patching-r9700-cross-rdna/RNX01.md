---
id: RNX01
order: 1
plan: patching-r9700-cross-rdna
state: deprecated
created-at: '2026-10-03T01:31:05.621829+00:00'
breadth: ''
skill: advanced
created-by: codex
work: M
priority: P0
---

# R9X01 — Source intake, exact mapping, baselines, and architecture capability matrix

## Description

Produce the evidence bundle that makes R9X02–R9X08 implementation-safe: exact source/target mappings, overlap dispositions against existing BigCherry patches, live Qwen4Exp operator census, and an RDNA4/RDNA3/RDNA2 capability matrix. No optimization patch starts before this is complete for its operator family.

## Steps

- Inspect the r9700-stack inventory and kernels, adapters, and tests listed in the source inventory.
- Map each source function/symbol to the llama.cpp graph op, current backend function, existing BigCherry owner, and a disposition: direct-port, concept-port, already-owned, or reject.
- Record production Flash-Next operator counts and timing for gfx1201 and gfx1100, adding gfx103x when available; separate decode, MTP verify, short prefill, and long prefill.
- For tensor split, record per-rank calls and communication boundaries.
- Classify every candidate for wave/intrinsic, LDS, BF16/FP8/MXFP4, UVA/system-memory, and host/P2P assumptions.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

- notes/kernel-inventory.md
- PROGRESS.md
- notes/replacement-plan.md
- notes/review-fable.md
- kernels/build.sh
- kernels/r9k_*.hip
- kernels/third_party/davetha/r4d_lru.hip
- r9700_vllm/**
- src/llama-arch.cpp
- src/models/qwen4exp.cpp
- ggml/src/ggml-cuda/gated_delta_net.cu
- ggml/src/ggml-cuda/fattn-tile.cuh
- ggml/src/ggml-cuda/mmvq.cu
- ggml/src/ggml-cuda/rope.cu
- ggml/src/ggml-cuda/rope.cuh
- ggml/src/ggml-cuda/ggml-cuda.cu
- common/arg.cpp
- tools/llama-bench/llama-bench.cpp

## Validation

The evidence note or amended plan contains a concrete target symbol/file or explicit mapping gate, overlap disposition, baseline timing, and architecture classification for every R9X02–R9X08 candidate; traces include BigCherry activation markers and distinguish per-rank communication.

## Effort & Risk



## Standards

Fail closed on unsupported architecture, shape, type, or missing mapping evidence; preserve source provenance and existing patch ownership.

## Acceptance Criteria

- Every R9X02–R9X08 candidate has a concrete target or explicit mapping gate.
- Every candidate has an overlap disposition, baseline timing, and architecture classification.
- No 1300+ patch is created from source resemblance alone.

## Notes

Original source alias is R9X01. Capability tags are common, gfx12-native/gfx11-portable, gfx12-only-format, or reject. This item is the prerequisite for the rest of the campaign.

Verbatim legacy source retained during R9X→RNX migration:

# R9X01 — Source intake, exact mapping, baselines, and architecture capability matrix

Status: planned
Patch: none
Depends on: current `patch-refactor`; PNRO inventory
Source: `bkvargyas/r9700-stack@8dfda41f25f8ff6837cce48bd52b7fd249648f0e`



GPT design pass (request req_83e7cdc000be4b9e, completed): lock each optimization to an exact source-to-target mapping before implementation. Historical candidates included Q8 attention-vector, HC inject gate and PLE H2D attribution. **HC inject gate/POST is already delivered** by QFP35/1355 with 1344 indexing; RNX04 retains only a profile-gated router question. Keep verified facts, hypotheses, and hardware-only claims separate.



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE any live census into QFP13; do not start the old umbrella" was NOT applied; this item stays open. Why: docs/planning/active/patching-r9700-cross-rdna/RNX01.md:18-26 requires source-to-llama.cpp mapping, full RDNA capability matrix and operator baselines across decode/MTP/prefill, while docs/planning/active/patching-qwen-flash-next/QFP13.md:60-78 owns only local Flash-Next decode launch census and routing candidates to their implementation owner. RNX09.md:20-31 continues to depend on the cross-RDNA intake/mapping. Active items that reference this one: RNX09. Do not collapse the R9X source/capability and multi-phase architecture intake into QFP13's decode-only launch census.

Deprecated 2026-12-06 (owner direction 2026-12-05: Radiance only, no llama.cpp work). This item's work target is the llama.cpp engine, its patch tree or its measurement recipes; a read-only audit found nothing under engines/radiance that references it. Nothing was deleted: the patch tree, recipes and evidence are unchanged. To revive: set the state back to pending (the planning tool moves it back to active/) and re-check its steps against the current llama.cpp pin.

## Goal

Produce the evidence bundle that makes R9X02–R9X08 implementation-safe: exact source/target mappings, overlap dispositions against existing BigCherry patches, live operator census on Qwen4Exp, and an RDNA4/RDNA3/RDNA2 capability matrix. No optimization patch should start before this is complete for its operator family.

## Exact files to inspect

External inventory: `notes/kernel-inventory.md`, `PROGRESS.md`, `notes/replacement-plan.md`, `notes/review-fable.md`, `kernels/build.sh`, all `kernels/r9k_*.hip`, `kernels/third_party/davetha/r4d_lru.hip`, and the corresponding `r9700_vllm/**` adapters/tests.

BigCherry overlap roots: `patches/1001_hip_internal_allreduce`, `1004_rms_norm_mul_rope_fusion`, `1201_rd20_attn_gate_tp_split`, `1202_rd04_bf16_flash_attn_tile`, `1203_rd050607_rdna4_wmma_fa_q6k_mmq`, `1207_rd17_moe_topk_down_fold`, `1221_rd50_gdn_chunked_recurrence`, `1235_rd09_q81_activation_cache_foundation`, `1237_rd30_moe_mmq_compact_grid`, `1241_rd33_mmvq_q8_0_f32_decode`, `1244_gp11_internal_allreduce_nway_root`, `1250_nro01_allreduce_q8_wire`, `1252_nro03_allreduce_p2p_provider`, `1253_nro04_gfx1100_bf16_chunked_gdn`, `1254_nro05_gdn_mtp_prefix_tail`, `1255_nro06_adaptive_mtp_depth`, `1256_nro07_topk_hybrid`, `1257_nro08_topk_wave32`, `1262_nro15_mmvdq`, `1265_rd30b_moe_mmq_compact_grid_rdna4_rdna2`, `1266_rd05_wmma_fa_tileq_sync`, `1267_rd07_q6k_mmq_scale_fold`, `1270_pnro14_rdna35_fa_tile_d256`, `1272_ar_host_compressed_wire`, `1273_iq_mmvq_rdna_tuning`, `1274_mmvq_kquant_f32_decode`, `1275_ar_small_latency`, `1276_ar_adaptive_nway`, `1277_ar_size_trace`, `1278_qwen4exp_sm_tensor`, `1279_moe_routing_dump`, `1280_qwen4exp_mtp_kpool_alloc`, `1286_draft_local_shared_tensors`, `1290_vulkan_allreduce_host_f32`, `1291_ar_cpu_root`, `1292_kpool_tail_truncate`.

Known llama.cpp targets already verified from current patches: `src/llama-arch.cpp`, `src/models/qwen4exp.cpp`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml/src/ggml-cuda/fattn-tile.cuh`, `ggml/src/ggml-cuda/mmvq.cu`, `ggml/src/ggml-cuda/rope.cu`, `ggml/src/ggml-cuda/rope.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `common/arg.cpp`, `tools/llama-bench/llama-bench.cpp`.

## Deliverables

Create an R9X evidence note or amend these plans with: source function/symbol -> llama.cpp graph op -> current backend function -> existing BigCherry patch owner -> proposed R9X disposition. Mark each candidate `direct-port`, `concept-port`, `already-owned`, or `reject`.

Record operator counts and timing for the production Flash-Next workload on gfx1201 and gfx1100; add gfx103x when available. Use rocprof/kernel traces plus BigCherry activation markers. Separate decode, MTP verify, short prefill, long prefill. For tensor split, record per-rank calls and communication boundaries.

## Capability matrix

For each source kernel, identify use of gfx12-only WMMA/intrinsics, wave-size assumptions, LDS footprint, BF16/FP8/MXFP4 hardware dependence, UVA/system-memory assumptions, and host/P2P assumptions. Classify:
- `common`: same algorithm can compile/run everywhere with tuning only.
- `gfx12-native/gfx11-portable`: dataflow reusable but math primitive/tiling changes.
- `gfx12-only-format`: format depends on hardware support; do not emulate unless E2E model wins justify it.
- `reject`: no matching llama.cpp hot path or already fully covered.

## Acceptance

R9X01 completes only when every R9X02–R9X08 candidate has a concrete target symbol/file or an explicit mapping gate, an overlap disposition, a baseline timing, and an architecture classification. Do not create 1300+ patches from source resemblance alone.

## Change Log

- 2026-10-03T01:31:05.621829+00:00 (created-by): Created by codex
- 2026-10-03T01:38:22.229806+00:00 (updated-by): Updated: section:notes
- 2026-10-03T02:17:58.367730+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4203
- RV4212

## Ledger-events

- chg_20261003_040736_removed-redundant-host-synchro_1519
- 2026-10-03T04:07:39.321793+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T04:24:57.493843+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:21:01.973050+00:00 (updated-by): Updated: section:notes
- 2026-12-06T05:27:44.860595+00:00 (state-transition): State: pending → deprecated
