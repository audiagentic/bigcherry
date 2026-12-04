---
id: RSC34
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-04T04:25:29.808246+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Prepare Qwen 35B IQ8R native-local RAD deployment before RUM16 cutover

## Description

Prepare and qualify Qwen 35B INT8 RAD on existing matched Radiance without waiting for full MoE migration. Working identity Qwen3.6-35B-A3B; confirm owner wording Qwen4 35B before converting a different checkpoint. RUM17 retains model admission; RUM19/RUM14 retain shared execution/materialisation. No legacy Runner IQ8R extensions.

## Steps

A Verify actual local container and exact model identity; use existing artifact first. B Reproduce BF16 conversion with pinned upstream recipe, bounded subset, space and provenance checks; not a gate to first serving. C Matched native-local TP1 R9700 and TP2 2x XTX declaration/fit (TP2 preferred if eligible), helpers off. D Native YAML, offline parser/resolver, leased actual graph/issue/memory/smoke/quality. E Independently qualify MTP, context, concurrency and KV, then promote only passed layouts. F Same-container native helper A/B after applicable RUM19/RUM14/RUM17 gates; RUM16 retains retirement, RHP13 owner hold.

## Detailed Solution & Technical Design

RUM17 pins StillDeadcode/qwen3.6-35b-a3b-iq8r revision 38301fafc3e711759dfd207b995cddda874a54b9, 37625835520 bytes, SHA256 3f3dffb91b4584227b958d244846b3f951df4e5b2ae80bc60a92494056cc112e. World1 metadata passed, full inference and TP2 issue pending. Verify actual installed matched pin/slice (recorded 2041.3.0 fe12b49a610b6b7f57f747a84369441a258fabe3/0f1438dc). IQ8R trunk i8 FWHT128 group256 u8 scale + BF16 row scale; routed GU/down i8 group128 BF16 scale; shared GU group256/down128. Router/shared gate/delta a,b/norms/embed/vision BF16. Head unrotated i8 group128; draft head u2 group128. Quant descriptor w8a8_fwht128 selects qwen35moe_w8a8; never qwen4exp or FP8 requant. Native grouped moe_gemm_i8a8 with rotated activations must actually issue for GU/down decode/prefill/tail and native trunk/shared/GDN/head/KV rows. TP2 verify group alignment, code/scale planes, duplication and exact collectives/routes. Do not copy 27B dense splits.

## Code Samples & Guidance

Matched upstream source tools/rad_convert.cpp, data/recipes/q36-35b-a3b-iq8r.recipe: `rad-convert <pinned BF16 dir> --recipe data/recipes/q36-35b-a3b-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 -o <scratch>/q36-35b-a3b-iq8r.rad`. Reverify installed tool and recipe hash, RADIANCE_HOME and provider hierarchy, --list-quantizers, actual source revision/tokenizer/template/license, role coverage, offsets, planes, finite dequant samples; no forced conversion if existing container good. ~70GB BF16 + 37.6GB output plus measured scratch; budget 150GB+ free provisionally if same volume. Hash comparison only if deterministic exact inputs/tools. Atomic publish. No conversion or GPU run during planning.

## Files

engines/radiance/configs/ candidate qwen35b-iq8r-tp2-2xtx.yaml and qwen35b-iq8r-r9700.yaml only if eligible; existing native recipe (no BC duplicate unless needed), docs/reference/engines/radiance/models/qwen3.6-35b-a3b.md, serving parser/resolver/roster tests, RCS27 harness and existing evidence store. Native arch/qwen35moe_w8a8, arch/qwen35_fp8, arch/common/rad_block_moe_q.h and tools/rad_convert.cpp for investigation. No legacy moe-remote modifications.

## Validation

Verify actual RAD hash and rad-info, converter subset, matched native declaration, per-projection provider/shape/layout/activation, and per-rank projected memory. On leased hardware verify actual BDF and kernel issue, startup, generation, chat and streaming, same-source quality via MEN17/RCS27/RAD08/RHP12, no remote routes, peak VRAM/RAM and throughput receipts. Expand MTP and context only after text baseline. Use existing parser/roster tests and installed Gate E; record unsupported cells explicitly.

## Effort & Risk

Medium deployment work; actual gfx1100 native grouped IQ8R coverage and per-rank fit not yet verified. Exact model identity is a gate. Existing IQ8R artifact makes conversion optional for initial serving; no unsupported fallback, no production change or GPU job during plan creation.

## Standards

Use existing bc-serve, native YAML and x-bigcherry schema; no second launcher/loader/registry/executor or legacy Runner IQ8R. Initial text context 2048, one sequence, batch 64 then 256, spec=0/mm=0 through matched parser, exact TP wire/p2p off when supported, native-admitted KV dtype, bounded host pool and host-KV reservations. 2x XTX aggregate 48 GiB vs ~35.04 GiB file (gross only); R9700 32 GiB needs native host tier. Derive actual per-BDF memory incl duplicated weights, runtime/scratch/KV, host MemAvailable/cgroup/memlock/pinning; no fixed host budget from gross difference. No broker/remote/live movement. Unsupported rows/fit remain blocked; coordinate minimal native fix with RUM17/RCS27, no silent fallback. Reuse baseline in H4a identical checkpoint; RUM19/14/17 own helper cutover.

## Acceptance Criteria

Pinned verified RAD and reproducible conversion receipt; at least one native-local text layout passes real device issue, bounded memory, generation and existing quality gates or remains pending with precise blocker. Qualified native YAML and baseline evidence for H4a, no production promotion before installed gates; MTP and long contexts separately qualified. Same container for later native helper cutover.

Capacity is a first-class gate: publish per-rank measured native plans and actual inference for 262144 session and 2/4/8 sequence targets where eligible, with output allowance, safe pinned host retention, same-checkpoint restore and no new swap. If desired active capacity or retained history is not achieved, record blocker and next eligible topology; do not mark untested formats or TP3 passed.

## Notes

Owner called model Qwen4 35B; current project and public records identify Qwen3.6-35B-A3B. Confirm identity before a different conversion. Recipe/source anchors read in rum19 scratch copy, reverify installed matched tool. RUM16 remains roadmap; no duplicate native helper implementation.

## Change Log

- 2026-12-04T04:25:29.808246+00:00 (created-by): Created by agent
- 2026-12-04T04:26:05.001207+00:00 (updated-by): Updated: section:steps
- 2026-12-04T04:26:12.707252+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-04T04:26:20.470141+00:00 (updated-by): Updated: section:code_samples
- 2026-12-04T04:26:28.320631+00:00 (updated-by): Updated: section:files
- 2026-12-04T04:26:37.913786+00:00 (updated-by): Updated: section:standards
- 2026-12-04T04:26:45.365884+00:00 (updated-by): Updated: section:effort_risk, section:notes
- 2026-12-04T04:27:20.544654+00:00 (updated-by): Updated: section:validation

## Reviews

- RV9812

## Capacity Targets And Byte Model

Primary objective: 262144 token session and 2/4/8 simultaneous sessions where admitted, plus retained history of 1M/2M tokens or more as measured. F4 q35 world1 receipt: 10 full-attention and 30 GDN layers, 16 query / 2 KV heads H256, GQA8, GDN 16 key/32 value heads H128, conv width4, expert width512. core/mem/kv.cpp:174-190/202-238, abi/rad_builder.h:83-100: BF16 20480 bytes/token aggregate unique, native I8 10320, E4M3 10240, B16I8 15680, B16F8 15360, V4 8000, K6V4 7040. At 262144 tokens: respectively 5, 2.5195, 2.5, 3.8281, 3.75, 1.9531, 1.71875 GiB. These are paged payload only; MTP, padding/replicas, active state and transient costs extra. Spec0 f32 GDN 60MiB + 1.40625MiB BF16 conv state per session/snapshot payload; 72 slots ~4.32GiB prior to overhead; verify actual measured slot bytes and policy. f16 state candidate separate quality gate, not default. At TP2 one KV head/rank, capacity=min(rank usable KV bytes/10240 BF16 or /5160 I8), round down by page. At TP4 duplicates KV; use physical per-rank bytes not aggregate unique. No gross VRAM fit promises.
- 2026-12-04T04:52:35.567296+00:00 (updated-by): Updated: section:Capacity targets and byte model

## Native Topology Ladder

T0 TP1 R9700 32GiB host experts: control, not capacity favourite. T1 TP2 two XTX 48GiB, no helpers, BF16 then native i8 if admitted; compare all-resident and constrained native host experts. T2 TP2 XTX+R9700 56GiB; extra 8GiB may be stranded by symmetric head/weight slices and smallest rank, measure per-rank plans, mixed providers and host collectives; no assumed speedup. T3 TP3 2XTX+R9700 80GiB is BLOCKED on current inspected source: qwen35_fp8.cpp:610-611 passes default geom_from, rad_arch.h:1494-1525 requires positive whole GQA shares (2 heads), 1578 divides 16 query heads by 3, 1605 divides 512 width by 3, qwen35_fp8.cpp:725-727 divides 16/32 GDN heads, 901-921 shared width divide. Investigate generic attention subworld 2+1 rank (third attention-zero, executes GDN/MoE) vs uneven Q split 4/4/8 with KV replication (GQA4/4/8), GDN 6/6/4 or 4/4/8 key heads paired 2x value, expert FFN 128/128/256 in block-aligned ownership. These are feasibility examples NOT valid config; shared expert/quantiser spans, Q/K offsets, exact reductions, MTP, cache group on attention-zero rank, rank-local byte/stride and native oracle all required. No padding or duplicated router contribution masquerading as support.
- 2026-12-04T04:52:43.506892+00:00 (updated-by): Updated: section:Native topology ladder

## Optimised Topology Ladder

T4 preferred after RUM19 H4a: TP2 XTX engines with R9700 native helper, or XTX+R9700 engines with spare XTX helper, compare same checkpoint/latency/memory. Free engine weight bytes for GPU KV, preserve whole expert ownership, protected/shared and exact once route. Each helper's required memory and transients included; never assume remote expert format from legacy W4. T5 possible TP2 engines + two helpers including 6900 XT only if gfx1030 native IQ8R helper row/transport qualifies; no forced fourth card. T6 TP4 full engine 96GiB gross assuming 16GiB 6900 XT, only feasibility: 16 Q, 2 KV -> 4 Q/1 KV per rank, duplicated K/V, 128 expert slice, 4/8 GDN heads, gfx1030 engine role not qualified (RSC28). Shared down alignment, MTP/head sharding, actual per-rank fit and slower links test; no capacity claim. Distinct option TP2 all-GPU baseline + RAM retention vs TP3 engineering vs helper offload; rank by measured active context/TTFT/decode/host contention, not aggregate VRAM.
- 2026-12-04T04:52:52.311552+00:00 (updated-by): Updated: section:Optimised topology ladder

## Kv Format Eligibility And Tests

Current inspected qwen35_fp8.cpp:740-774/2079-2085 explicitly admits E4M3 and packed formats only H256 GQA6; Qwen35 is GQA8. BF16 first. Native i8 source geometry rows exist in libr4d/r4d_attn_paged_gqa8.hip; verify fused writer, native dtype parser, gfx1100/1201 providers, actual issue and quality. E4M3/B16I8/B16F8/V4/K6V4 BLOCKED pending RUM23 affected GQA8 admission and real read/write/codec/geometry coverage. Do not merely loosen guard. Compare BF16 same checkpoint quality, exact native byte oracle, partial pages, long prefill, decode, MTP and host demote/restore; prefill QK/PV independent. RUM23 review owns source audit; scope missing rows under RCS27/appropriate native owner if justified, not new codec. Native active KV streaming separate: core/engine_bringup.cpp:1273-1296 disables packed streaming and architectures without kv_stream_ok; qwen35 probe does not set it in inspected source. No assumption host retained cache can attend to live off-device pages. Treat active streaming experimental only after actual supported architecture/reader/writer and measured PCIe cost, not initial path.
- 2026-12-04T04:52:59.647748+00:00 (updated-by): Updated: section:KV format eligibility and tests

## Host Retention And Admission

Use existing RSC30 overlap with prefix closure after native local baseline, not a new cache. x-bigcherry.memory.host-kv-mib accepts 0, fixed MiB, auto (1.5x measured GPU KV), '<n>x kv', '<n>x session' (SERVING_MANIFEST.md:63-92); cap all via actual measured host room, checkpoint storage, reserve, cgroup and pin/memlock. Host-pool-mib per engine rank (s8_rules.cpp:98-117); host-KV aggregate, charge staging, replicas, snapshots, transient copy/retiring, OS and other services. 188GiB observed host with ~35GiB free at read time, not a reservation; swap already in use. Check no incremental swap under lease; no cache dropping or interfering with agents. Host budgets 0/16/32/48/64GiB ceilings only if admitted; at BF16 16/32/64 GiB ~0.84/1.68/3.36M tokens payload; i8 ~1.66/3.33/6.66M. Count only distinct reachable and resumable tokens, exclude duplicates; active context still VRAM. RSC31 snapshot slot sizing and deepest surviving checkpoint may be binding; derive count from session/retention ladder, measure slot eviction, avoid restoring unresumable tail. Do not copy 27B 72 slots blindly; no forced fixed override. Check exact current RSC31 admission implementation and receipts; docs alone not proof. 20% reserve is proposed site default (37.6GiB), honour calibrated floor.
- 2026-12-04T04:53:07.318141+00:00 (updated-by): Updated: section:Host retention and admission

## Capacity Validation And Decision Matrix

Run offline declaration/plan per actual rank at context 2K,32K,64K,128K,262144; spec0/mm0, then MTP separately. F4 host-only TP2 failed missing ar_rmsnorm_quant_fp8 (collective not loaded); recheck matched device build not a GPU miss. Record per-BDF resident vs tiered weights, true GPU KV pages and min-rank logical tokens, checkpoints/state/scratch, host budget; require 262K session admission plus output room then 2/4/8 simultaneous if supported. Test exact prefix pressure with distinct histories, common prefix fanout, cold pushers, evict GPU but survive snapshots, return 32K/128K/231K, verify all and compare outputs at equal cached counts. Measure cold prefill vs VRAM hit vs RAM restore, restored/recomputed tokens, H2D/D2H and TP traffic, p50/p95/p99 gap and TTFT, decode and prefill throughput, per-rank peak VRAM and pinned/RSS, swap increments, snapshot evictions; abort on mismatch, OOM/swap/hang. Matched workloads/power/seeds; tier off vs overlap B-D-D-B, simultaneous active streams and warm/cold traffic. Prefer TP2+RAM immediately if safe, move to helper if active capacity insufficient; TP3 only if measured benefit warrants architecture changes. Separate plan/review for TP3 implementation if needed, not RUM16 critical path. Publish explicit matrix PASS/BLOCKED/UNVERIFIED, no unmeasured speed claims.
- 2026-12-04T04:53:14.796114+00:00 (updated-by): Updated: section:Capacity validation and decision matrix
- 2026-12-04T04:53:58.883942+00:00 (updated-by): Updated: section:acceptance_criteria
