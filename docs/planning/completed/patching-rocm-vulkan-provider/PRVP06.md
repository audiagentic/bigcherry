---
id: PRVP06
order: 6
plan: patching-rocm-vulkan-provider
state: deprecated
created-at: '2026-10-19'
created-by: agent
priority: P2
work: M
---

# Vulkan wide FWHT (1024–8192) — RDNA3/4 shader and real-route gate

## Description



## Steps



## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation



## Effort & Risk



## Standards



## Acceptance Criteria



## Notes

DEFERRED VULKAN PORTFOLIO 2026-11-22: Explicit user-directed Vulkan implementation pause from 2026-09-10 remains in force. Vulkan wide-FWHT shader family (1024-8192) is Vulkan-specific with no currently authorised route or hardware lane. This item is parked as deferred, NOT completed, superseded, deprecated, implemented or promoted; its original source/negative/hardware acceptance remains mandatory. Resume only via Planning API state->pending after a new owner review confirming: Resume after RRVP02 unpause and a real pinned wide-FWHT operation on the intended model with measured exposed wall. Prove exact shader bounds, scalar oracle, all sizes/strides, F32 parity, shader compiles and fallback, then only consider a default-off variant with positive CI evidence. Do not infer a need from external CUDA/HIP FWHT work. Shared HIP/ROCm identity, SDK, provider capabilities and benchmark controls remain active under their separate owners; this deferral does not block them.

## Decision (2026-10-19, BCOP329)

**PENDING / BLOCKED_VULKAN_PAUSE / NO BIGCHERRY WIDE ROUTE PROVEN.** Upstream llama.cpp [#29772](https://github.com/ggml-org/llama.cpp/pull/29772) offers an implementation-level wide Walsh–Hadamard shader (not a general GEMM tuning or dispatch-policy proposal). Do **not** port or queue GPU work until RRVP02's user-directed Vulkan implementation pause is lifted, the exact model/width/pipeline route is demonstrated, and exposed E2E opportunity is quantified. Current Qwen4Exp uses Hadamard hints at attention rotations, but the repository does not establish a 1024–8192 transform width on an active BigCherry model. Neither a hint nor a green backend-op test proves that the shader ran. Do not infer a wide route from an upstream Bonsai 2 benchmark.

The selected independent branch was feat/rad13-fp8-worker (Audumla 8aa65ee, 2026-10-19 15:08:56 UTC, after a concurrent RAD13 advancement). In the 12 hours preceding the audit, independent BigCherry work was RAD13 FP8 worker/PR #330, RCS09/RCS05 expert-shape, RAD11/12/10 helper lanes, release/WSL; these are protected. No independent wide Vulkan FWHT implementation, plan, patch, BigCherry PR, benchmark or recorded queue was identified. Recent BCOP322 Vulkan RMSNorm, BCOP325 Q4 HIP FA, BCOP327 Q8 SET_ROWS, BCOP328 GDN CONCAT are distinct. Off-repository hardware queues cannot be verified. Recheck immediately before any future implementation.

## Actual source and execution chain

- Graph construction: pinned llama.cpp b11552 \`src/llama-impl.h::llama_mul_mat_hadamard\` builds \`ggml_mul_mat(ctx, rot, res)\`, sets \`GGML_HINT_SRC0_IS_HADAMARD\`, and reshapes the result. Examples: \`src/models/qwen4exp.cpp\` rotates q/k/v and attention output if the relevant rotation tensor exists; \`src/models/deepseek4.cpp\` has indexer/attention uses. **Measure src1->ne[0] and executed backend for each real node**; do not infer 8192 from model embedding size.
- Pinned \`ggml/src/ggml-vulkan/ggml-vulkan.cpp::ggml_vk_can_use_fwht\` requires zero additional fused ops, Hadamard hint, contiguous src1, F32 src1/dst, and a non-null width-specific pipeline. \`ggml_vk_fwht_pipeline_idx\` recognizes only 64/128/256/512. \`ggml_vk_fwht\` dispatches \`ceil(n_rows/4)\` groups capped by maxComputeWorkGroupCount[0], with grid-stride row iteration and normalized F32 output. Wider widths use ordinary dense \`MUL_MAT\`; the Vulkan backend remains the owner of its fallback, buffers and descriptor lifetime.
- Pinned \`ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp\` uses four rows/workgroup, one subgroup per row with XOR shuffle or a shared-memory alternative, a register array of N/BLOCK_SIZE floats per invocation, and two butterflies phases. \`ggml-vulkan-types.h\` has four F32 pipeline slots; \`vulkan-shaders-gen.cpp\` generates only F32 shader variants.
- Upstream #29772 changes those exact four files: eight width slots (64..8192); width/feature/resource-aware pipeline construction; F16 and F32 source variants; \`fwht_rows_per_wg[idx]\` used at dispatch; a 256-thread, **one-row** shared-memory path for width >512; F32 output. F16 requires \`shaderFloat16\` and the stacked [#29101](https://github.com/ggml-org/llama.cpp/pull/29101) source-variant change. Never apply #29772 as an isolated hunk onto b11552: re-evaluate upstream merge and both prerequisite diffs against the current pin. CUDA [#29100](https://github.com/ggml-org/llama.cpp/pull/29100) was merged 2026-10-08; that does not mean Vulkan is absorbed.
- \`fwht.comp\` for wide N uses \`BLOCK_SIZE=min(N,256)\`, \`ROWS=1\`, \`EL_W=N/256\`, \`shared float shmem[ROWS*N]\`. First log2(256)=8 stages exchange values via LDS with **two barriers per stage**; remaining log2(N/256) stages combine lane-local registers; final barrier protects shared-memory reuse across grid-stride rows. The one-row geometry avoids the four-row 8192*4*4=128 KiB LDS requirement. For N=8192: 32 KiB LDS and 32 F32 values per lane before compiler temporaries. Register allocation, spills, occupancy, bank conflicts and barrier cost are **unmeasured** on gfx1100/gfx1201.
- Admission must preserve the exact current \`ggml_vk_can_use_fwht\` semantics: hint, no fusion, contiguous src1, F32 dst, src1 F32 or supported F16, pipeline non-null, width list, workgroup-invocation and maxComputeSharedMemorySize limits, existing Intel driver exclusion. On unsupported devices/widths (including 16384) preserve dense \`MUL_MAT\` without a new dispatcher, allocator, configuration or telemetry system. Wave32/64 is a **device-reported Vulkan subgroup** condition, not an assumption from PCI identity.

## Work, memory and numerical bounds (theoretical, not measured)

For N=8192, 2048 F16 input rows: 8192*2048*2 = **32 MiB** input, F32 output = **64 MiB**, minimum logical read+write = **96 MiB** per transform, excluding descriptor, cache and fallback traffic. Wide shared tile = 8192*4 = **32 KiB**. An FWHT executes N*log2(N) add/sub results per row: **218,103,808** for 2048 rows. A dense 8192x8192 matrix product with 2048 rows requires about 137.44 billion multiply-adds (about 274.88 GFLOP if counted as two operations). This is an algorithmic work comparison, **not** a physical HBM measurement, E2E ceiling, or proof the dense route materializes its matrix on every call. The transform must still write every output and process every input row; fewer outputs/rows are correctness failures.

The Hadamard transform uses butterfly sign/order and \`1/sqrt(N)\` scaling at input. F16 input is converted to F32 before butterflies, F32 output; compare against dense F32 reference with explicit rounding tolerances. Do not claim universal bit identity with dense GEMM. Test exact integer-input butterflies separately from scaled F32/F16 and track max abs/rel/ULP, logits/KLD and greedy/MTP behavior.

## Bounded discriminator and implementation sequence

**Gate 0 — no shader edit.** On a terminal existing BigCherry receipt or a read-only graph census, capture \`(model digest, GGUF rotation tensor, graph node ID, src1 type, src1.ne[0], rows, strides, hint, fusion count, backend, physical GPU UUID, ICD/driver, subgroup, shaderFloat16, LDS/workgroup limits, actual pipeline identity)\`. \`GGML_VK_PERF_LOGGER=1\` labels \`MUL_MAT_VEC\` from the graph op and **cannot prove FWHT** (upstream #29101). Use a bounded temporary shader-pipeline selection trace or equivalent existing pipeline diagnostic; remove it after the proof. If no 1024–8192 F32/F16 Hadamard-hinted Vulkan node exists on representative BigCherry models, terminalize \`NO_WIDE_FWHT_ROUTE\` and do not port. No unrelated model, Qwen4Exp width or external Bonsai2 receipt may substitute for route proof.

**Gate 1 — source and cheap static tests, only after RRVP02 resumes.** Check #29101/#29772 merge/pin absorption. Prefer bump/adopt upstream as one composed change, not a new local shader fork. Run source/diff composition against the actual pinned tree; check shader variants generated and pipeline arrays initialized, 64..512 unchanged F32 controls, F16 feature negative, no subgroup-shuffle shared fallback, 16/32/64 KiB LDS, max workgroup invocations 128/256/1024, 1/3/4/5/7 row tails, grid-stride coverage, 16384 fallback, non-contiguous and fused negatives. Fail closed on any null pipeline or unsupported feature. Use the existing shader-generation and backend-op tests, not a new provider abstraction.

**Gate 2 — correctness and resource.** \`test-backend-ops -b Vulkan0 -o MUL_MAT_HADAMARD\` and \`-o MUL_MAT\`, direct 64/128/256/512 controls plus 1024/2048/4096/8192 F32/F16, and 16384 fallback. Confirm **actual pipeline identity**, not only pass counts. Compare reference values and outputs at zero, signed, extremes, non-multiple-of-4 row counts, multi-ubatch, repeated same-process requests, long context and graph replay/rebind. Track GPU timestamps, VGPR/spills/occupancy, LDS, shader compilation failures, logical input/output counts, scratch and descriptor lifetime. Test real logits/KLD/greedy and MTP acceptance only if an eligible production route exists. No missing work or silent CPU/BLAS fallback is an optimization.

**Gate 3 — measured admission/promotion.** First measure serialized/exposed FWHT fallback wall share. A 3% throughput target requires >=2.9126% *removable baseline wall latency* even with a perfect replacement. If lower, \`BELOW_CEILING\` without hardware patch. Otherwise paired control/current-pin versus composed upstream candidate on **gfx1100 and gfx1201 separately**, Vulkan driver/ICD pinned, no GPU P2P assumption, n=512 control and n=1024/2048/4096/8192, rows 1/3/7/2048, F32/F16, pp512/pp2048 and tg128/MTP only where executed. Four independent sessions, >=10 order-balanced paired rounds/session; record kernel and E2E, physical bytes/bandwidth plausibility, occupancy/spills, unchanged work/outputs/acceptance and <=1% unrelated-control regression. Promote only if CI95-low >=3% representative E2E gain and all correctness gates pass; else \`NUMERIC_FAIL\`, \`REGRESSION\`, \`NO_GAIN\`, \`UNSUPPORTED_ROUTE\` or \`PIN_ABSORBED\`.

## Evidence, other engines and ownership

**External AMD, not BigCherry:** #29772 reports Radeon 860M (gfx115x) Bonsai 2 27B Q2_0 pp512 59.2 -> 66.4 t/s (+12.2%), pp2048 55.8 -> 62.2 (+11.5%), tg64 7.26 -> 8.17 (+12.5%), unchanged KLD; wide 8192 F16 op 160 ms -> 1.7 ms. MoltenVK M5 Pro 2048-row F16 op N8192 76,355 -> 2,011 microseconds and 32/32 Hadamard + 1132/1132 MUL_MAT tests. Neither proves a BigCherry gfx1100/gfx1201 gain. No BigCherry wide FWHT benchmark or hardware build ran.

[vLLM's \`vllm/v1/attention/ops/int4_per_token_head.py\`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/int4_per_token_head.py) implements ROCm-capable Triton MMA Hadamard only for D<=128 (and a CUDA HadaCore tier); it is a useful numerical/feature fallback comparison, **not** a wide 8192 Vulkan replacement or AMD performance receipt. SGLang provides no directly established compatible wide ggml shader.

**Owner:** PRVP06 alone owns this Vulkan wide-FWHT source/route/qualification decision. RNX07's WHT *collective* is a different operation; RNX08's PLE/norm-RoPE, PRVP05 Vulkan RMSNorm, PRBE21 GDN CONCAT and RNX02 attention are independent. RRVP02 retains provider/Vulkan pause authority. No edits to active RAD13/RCS09/RAD11/12/10 or their plans/patches/queues. BCOP329 is only the action ledger, not another design.

**Host-only audit fixture:** 208 accepted geometry cases, 80 fallbacks, 1456 row-tail coverage cases, 66 exact integer butterfly comparisons and seven negative gates passed; Python compiled. This models shader grouping and capability gates but **does not** compile GLSL, prove shader F32 numerics, inspect ISA, run a GPU, or measure performance. No patch, benchmark queue or hardware lane was created.

References: [llama.cpp #29772](https://github.com/ggml-org/llama.cpp/pull/29772), [#29101](https://github.com/ggml-org/llama.cpp/pull/29101), [#29100](https://github.com/ggml-org/llama.cpp/pull/29100), pinned [fwht.comp](https://github.com/ggml-org/llama.cpp/blob/23b0202a189c44a54625aadcb37a946dd1d6278d/ggml/src/ggml-vulkan/vulkan-shaders/fwht.comp), pinned [ggml-vulkan.cpp](https://github.com/ggml-org/llama.cpp/blob/23b0202a189c44a54625aadcb37a946dd1d6278d/ggml/src/ggml-vulkan/ggml-vulkan.cpp).

## Reviews

- RV4575

## Change Log

- 2026-11-22T13:07:29.426087+00:00 (updated-by): Updated: section:notes
- 2026-11-22T13:13:00.992450+00:00 (state-transition): State: pending → deferred
- 2026-12-19T00:51:31.477364+00:00 (state-transition): State: deferred → deprecated

## Pause note (2026-12-19)

Parked under the Vulkan pause of 2026-11-22; the llama.cpp work this depended on is paused by the owner (see docs/planning/LLAMACPP_PAUSE.md). Deprecated, not completed: acceptance not met. To resume, create a successor against the then-current pin.
