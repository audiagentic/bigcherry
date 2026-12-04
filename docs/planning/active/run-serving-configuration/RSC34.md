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
