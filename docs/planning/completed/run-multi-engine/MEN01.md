---
id: MEN01
order: 1
plan: run-multi-engine
state: superseded
created-at: '2026-10-08T20:36:00.311928+00:00'
breadth: ''
skill: intermediate
created-by: agent
priority: P1
work: S
---

# Radiance inventory: build it on dev, what runs on which card, where the speed comes from

## Description

Gate for the group. Owner decision 2026-10-09: the second engine is standalone radiance (codeberg.org/StillDeadcode/radiance, Apache-2.0), not vLLM plus the radiance layer. Radiance is a C++/HIP inference server with a CMake build, an HTTP API that speaks OpenAI, Anthropic and llama-server's native protocol, and kernel libraries loaded as .so plugins through a C ABI: libr4d (gfx1200 / gfx1201 only), libref, libavx, libquant. The README says the engine starts on any AMD GPU family but another card needs a kernel library for it. Reference numbers to explain (one R9700, 4-bit Qwen3.8-27B, 2026-10-09): the vLLM + radiance container ~3,000 t/s prefill to 35K and ~2,470 at 111K; BigCherry llama.cpp on the same card 1,003-1,089 with MTP, 1,141-1,291 with no drafter, 764-857 at 111K.

## Steps

1. Clone at a recorded commit; read LICENSE, NOTICE, spec.md and the abi/ and arch/ directories; record what each kernel library covers and for which architecture.
2. Build on dev with the lab ROCm (${BC_VAULT_ROOT}/tmp/bc-rocm) for gfx1201; record the exact commands and any change needed.
3. State per card what can run today: R9700 (libr4d), RX 7900 XTX and RX 6900 XT (libref only, or nothing).
4. Checkpoint formats it loads (MXFP4 from AMD Quark, FP8, bf16, int8) and which of our models exist in one of them; the container already has /models/Qwen3.8-27B-MXFP4-mtpfp8 and a DFlash2-FP8 drafter.
5. rocprofv3 kernel census of one 24K prefill, grouped like prefill-kernel-table.py, beside the llama.cpp census.
6. Write the finding: which kernel family carries the lead, and what is card-specific.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

A build that starts and answers /health on dev; a component table with architecture coverage; one kernel census at 24K beside ours.

## Effort & Risk



## Standards



## Acceptance Criteria

Radiance builds from source on dev at a recorded commit, and the inventory states what runs on each of the four cards and which kernel family explains the prefill lead.

**Transferred MEN02 acceptance (independent gate):** Under MEN01, preserve MEN02's R9700 native Radiance 27B first-working-lane gate: source-pinned build and MXFP4 Qwen3.8-27B checkpoint, record model/quant/KV/context and exact R9700 physical identity, compare native /completion versus existing llama-server-compatible API using identical prompts, tokenizer/sampling and repeatable reference client; report TTFT/prefill/decode, run variation, output hash/full logits or honest noncomparability, and limits by model/card/context/API. The 2026-10-09 1.3-era R9700 measurement is historical only; require fresh current-pin DFlash2 and matched reference baseline before claiming present performance. MEN01 must also publish validated per-card engine/kernel inventory, which cards can run the checkpoint and a 24K kernel census/critical-path attribution proving the original prefill lead (not assumed from one run). MEN03's cross-engine adapter migration and MEN05 quality producer remain distinct owners. No new launcher, per-model policy or performance-profiling framework.

## Notes

Read-only on the container: start, measure, stop. No configuration change. Production llama-swap docker stays off.

2026-10-09 source read (no build yet). Clone on dev: ${BC_REPO_ROOT}/engines/radiance at 89cee7ce414486c717aa2085c99e1f522e4c0ea6 (radiance 1.3.0, 2026-10-08), Apache-2.0 with a NOTICE file. Findings from README and tree:
- Kernel libraries: libr4d (103 files of HIP kernels; built for gfx1200 / gfx1201 only), libref (reference implementations: attention, collective, GEMM, GDN, HC, MoE), libavx (CPU host backend; the README says it runs the test suite but does not serve at useful speed). No gfx1100 or gfx1030 kernel library. docs/PLUGIN.md documents writing a kernel library for another AMD card (its example names gfx1100).
- Architectures (arch/): qwen4exp_fp8 (Flash-Next), qwen35_fp8, qwen35_bf16, qwen35moe_fp8, llama_fp8, llama_dense_fp8, embgemma2.
- Flash-Next is a shipped model: qwen3.8-next-flash-fp8-iq4r-moe.rad (114 GiB; 4-bit experts, int8 trunk, MTP, vision), served with --tp 2 (also 3 and 4 ranks, docs/TP3.md) --max-model-len 200000 --placement expert_tiered --host-pool-mib 12288 --kv-cache-dtype fp8 --num-speculative-tokens 3. The README's serve flags are for two 32 GB R9700 cards. Qwen3.8-27B ships as FP8 (29 GiB) and MXFP4 (19 GiB) with a DFlash2 drafter.
- Tensor parallelism is built in (--tp N, exact and lossy wht6 / tiered-int8 all-reduce wires; libr4d has 2-rank and N-rank all-reduce kernels). Every rank needs a card the kernel library covers, so on dev only the single R9700 qualifies: --tp 1 only, until a gfx1100 kernel library exists.
- Quantisers (libquant): AWQ, AutoRound, and a `ggml` quantiser that runs llama.cpp's own quantize_<type> and unpacks the GGUF blocks into radiance's planes (q8_0, q4_0, q4_K, q5_K, q6_K, iq4_nl, iq4_xs, iq2_xxs, ...), so codes and scales are exactly llama.cpp's. rad-convert turns a Hugging Face checkpoint into a .rad container; docs/qwen3-8-flash-next-gguf-quant-recipes.md discusses the GGUF recipes.
- Build from source: C++/HIP, CMake + Ninja, ROCm 7.2 hipcc (ROCM_PATH), ./build.sh or cmake -DRAD_GPU_TARGETS=gfx1201; ctest labels gpu / oot. dev has /opt/rocm-7.2.4, so the source build should be possible there without the lab's own ROCm tree.
Consequences: (1) the like-for-like Flash-Next comparison needs two RDNA4 cards; with one R9700 only --tp 1 with expert tiering to host memory can be tried. (2) The route to using the XTXs is a gfx1100 kernel library plugin, which is the natural first patch-or-plugin project for MEN07. (3) The ggml quantiser means our GGUF quant choices can be carried over without re-deriving them. Still to do: the build, the per-card run check, and the kernel census.



BACKLOG TRIAGE 2026-11-04 (SUPERSEDED; revalidated against main 6eb31a708, verdict CONFIRM): `bigcherry inventory` exists and the radiance lab inventory is current (docs/reference/engines/radiance); the census this item asked for is superseded by it. Evidence: `bigcherry inventory` exists and the radiance lab inventory is current (docs/reference/engines/radiance); the census this item asked for is superseded by it. Still referenced by: QFP45, MEN07, MEN08, MEN03, MEN02. Original content kept below for history.



REOPENED 2026-11-04: an independent revalidation (against main 6eb31a708) rejected the closure recorded above, which had been based on a lighter check. It stays open. Why: MEN01.md:26,43 requires a 24K rocprof kernel census and per-card validated inventory, and MEN01.md:68 explicitly lists the build, per-card checks and census as unfinished. docs/reference/engines/radiance/LAYOUTS.md:24-30 describes current roles, but no paired 27B kernel-census evidence proves which family caused the original prefill lead.

CONSOLIDATION 2026-11-22 PHASE-5: receive MEN02. MEN01 is the engine introduction and hardware inventory owner; MEN02's first R9700 27B working lane is the model-level baseline slice of that same engine-introduction task, not another serve/build subsystem. Original acceptance still applies; the transferred gate is unfinished. Source is superseded for duplicate planning ownership, not completed on implementation, benchmark or live-hardware criteria. Where Vulkan is involved, implementation remains paused by owner directive.

2026-11-30 owner-approved controlling format scope: Retire mandatory first-working-lane legacy MXFP4 checkpoint and block-FP8 drafter control, not comparative API/hardware acceptance. Use supported current IQ8R/IQR Qwen 27B with actual native drafter, exact current pin and R9700/provider inventory; old-format results are historical only. Preserve matching tokenizer/sampling, TTFT/prefill/decode and independent quality evidence.

2026-11-30 RV4900: superseded by existing owner. ENG01 owns paired 24K and current supported R9700 API comparison; RCS27 provider/card inventory; MEN17 source-build/health and MEN05 quality. Preserve historical reference and explicit noncomparability; no unrelated engine work.

## Change Log

- 2026-10-08T20:36:00.311928+00:00 (created-by): Created by agent
- 2026-10-08T20:47:42.172651+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:validation, section:acceptance_criteria

## Ledger-events

- chg_20261008_212949_added-a-like-for-like-single-c_9270
- 2026-10-08T21:30:02.720551+00:00 (updated-by): Updated: section:ledger-events
- 2026-10-08T22:51:23.303074+00:00 (updated-by): Updated: section:notes
- 2026-11-04T03:45:34.270488+00:00 (updated-by): Updated: section:notes
- 2026-11-04T03:45:38.299887+00:00 (state-transition): State: pending → superseded
- 2026-11-04T04:42:47.557384+00:00 (updated-by): Updated: section:notes
- 2026-11-04T04:42:56.766439+00:00 (state-transition): State: superseded → pending

## Reviews

- RV4529
- 2026-11-22T11:08:40.451923+00:00 (updated-by): Updated: section:acceptance_criteria, section:notes
- RV4781
- 2026-11-30T00:19:35.138968+00:00 (updated-by): Updated: section:notes
- RV4900
- 2026-11-30T05:58:29.122242+00:00 (updated-by): Updated: section:notes
- 2026-11-30T06:00:58.442079+00:00 (state-transition): State: pending → superseded
