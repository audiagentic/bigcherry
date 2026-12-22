---
id: RSC34
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-04T04:25:29.808246+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: M
---

# Prepare Qwen 35B IQ8R native-local RAD deployment before RUM16 cutover

## Description

Ship the Qwen4-35B-A3B IQ8R + DFlash2 layout the 2026-12-16 windows showed fastest: whole-expert tp2 on the two 7900 XTX with no helper, 4 sessions of 262,144 tokens (1,048,712 tokens of KV): 13.56-13.67 ms a decode step, 140-144 tok/s one stream, 290-299 at four, cold 8K 1.42 s, 27K 4.83-4.89 s. Shipped as qwen4-tp2-xtx-iq8r (PR 2974): the leased start of the shipped file needed no heat seed. The owner decision of 2026-12-04 preferred helpers (R9700 and 6900 XT); measurements overturn it: R9700 helper 13.71 ms at 1 GiB and 15.39 ms at 16 GiB, the 6900 XT cannot start as a Qwen4 helper (its activation quantiser kernel is group 128 only), tp3 14.35 ms, one R9700 36.1 ms, draft depth 4 does not plan.

## Steps

A Config qwen4-tp2-xtx-iq8r.yaml shipped (PR 2974). B Remaining: KL against the container's reference on the standard document set (text identity is not the gate: numerics differ by placement), with a same-configuration repeat as the noise floor. C Decide whether a 65K variant is wanted (owner: one config).

## Detailed Solution & Technical Design

RUM17 pins StillDeadcode/qwen3.6-35b-a3b-iq8r revision 38301fafc3e711759dfd207b995cddda874a54b9, 37625835520 bytes, SHA256 3f3dffb91b4584227b958d244846b3f951df4e5b2ae80bc60a92494056cc112e. World1 metadata passed, full inference and TP2 issue pending. Verify actual installed matched pin/slice (recorded 2041.3.0 fe12b49a610b6b7f57f747a84369441a258fabe3/0f1438dc). IQ8R trunk i8 FWHT128 group256 u8 scale + BF16 row scale; routed GU/down i8 group128 BF16 scale; shared GU group256/down128. Router/shared gate/delta a,b/norms/embed/vision BF16. Head unrotated i8 group128; draft head u2 group128. Quant descriptor w8a8_fwht128 selects qwen35moe_w8a8; never qwen4exp or FP8 requant. Native grouped moe_gemm_i8a8 with rotated activations must actually issue for GU/down decode/prefill/tail and native trunk/shared/GDN/head/KV rows. TP2 verify group alignment, code/scale planes, duplication and exact collectives/routes. Do not copy 27B dense splits.

## Code Samples & Guidance

Matched upstream source tools/rad_convert.cpp, data/recipes/q36-35b-a3b-iq8r.recipe: `rad-convert <pinned BF16 dir> --recipe data/recipes/q36-35b-a3b-iq8r.recipe --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128 -o <scratch>/q36-35b-a3b-iq8r.rad`. Reverify installed tool and recipe hash, RADIANCE_HOME and provider hierarchy, --list-quantizers, actual source revision/tokenizer/template/license, role coverage, offsets, planes, finite dequant samples; no forced conversion if existing container good. ~70GB BF16 + 37.6GB output plus measured scratch; budget 150GB+ free provisionally if same volume. Hash comparison only if deterministic exact inputs/tools. Atomic publish. No conversion or GPU run during planning.

## Files

engines/radiance/configs/ candidate qwen35b-iq8r-tp2-2xtx.yaml and qwen35b-iq8r-r9700.yaml only if eligible; existing native recipe (no BC duplicate unless needed), docs/reference/engines/radiance/models/qwen3.6-35b-a3b.md, serving parser/resolver/roster tests, RCS27 harness and existing evidence store. Native arch/qwen35moe_w8a8, arch/qwen35_fp8, arch/common/rad_block_moe_q.h and tools/rad_convert.cpp for investigation. No legacy moe-remote modifications.

## Validation

Leased start of the shipped file on 2090.26.0 (13.67 ms at 65,536-token sessions; 13.56 ms at 262,144) and the layout windows; docs/design/radiance-qwen4-iq8r-multicard-20261216.md.

KL against the full-vocabulary IQ8R reference (recorded by 2090.27.1, exact TP2, i8 KV, drafting off; docs/evidence/RUM64/README.md, Qwen4 repeatability): 2110.13.0 mean KL 0.0131 to 0.0151 with 389 to 465 top-1 errors over three runs on identical inputs; 2.12.0 0.0159 with 482, the same in both runs; all 8,240 positions finite. The 2.12.0 error count exceeds the largest control by 17: that comparison is open under RUM66, not under this item. The 65K variant is not wanted (owner: one config).

## Effort & Risk

Medium deployment work; actual gfx1100 native grouped IQ8R coverage and per-rank fit not yet verified. Exact model identity is a gate. Existing IQ8R artifact makes conversion optional for initial serving; no unsupported fallback, no production change or GPU job during plan creation.

## Standards

Use existing bc-serve, native YAML and x-bigcherry schema; no second launcher/loader/registry/executor or legacy Runner IQ8R. Initial text context 2048, one sequence, batch 64 then 256, spec=0/mm=0 through matched parser, exact TP wire/p2p off when supported, native-admitted KV dtype, bounded host pool and host-KV reservations. 2x XTX aggregate 48 GiB vs ~35.04 GiB file (gross only); R9700 32 GiB needs native host tier. Derive actual per-BDF memory incl duplicated weights, runtime/scratch/KV, host MemAvailable/cgroup/memlock/pinning; no fixed host budget from gross difference. No broker/remote/live movement. Unsupported rows/fit remain blocked; coordinate minimal native fix with RUM17/RCS27, no silent fallback. Reuse baseline in H4a identical checkpoint; RUM19/14/17 own helper cutover.

## Acceptance Criteria

The shipped config starts, passes the canary and reproduces about 13.6 ms a step (met); a KL result against the reference is recorded (open).

## Notes

Owner called model Qwen4 35B; current project and public records identify Qwen3.6-35B-A3B. Confirm identity before a different conversion. Recipe/source anchors read in rum19 scratch copy, reverify installed matched tool. RUM16 remains roadmap; no duplicate native helper implementation.

2026-12-22 (AEDT) scoping only: a 16/8 (bf16_i8) KV cache for this layout. Nothing is built, and the lead is told before any building.

- Why it is refused now: the trunk is head_dim 256 with 16 query heads over 2 KV heads, so 8 queries a KV head (one KV head a rank at TP2). qwen4exp's probe and declare admit the packed cache only at gqa 6 or 12. The probe shares that geometry test with the E4M3 cache, so widening it has to leave E4M3 as it is.
- Attention rows missing at gqa 8, page 4, packed: prefill, decode and verify, and the gated Hadamard decode (attn_paged_gate_had_quant, which the rotated int8 trunk takes). Today's int8 rows for that geometry are libr3d-bc's gqa8_bs4 set. The packed store and fused store at head 256 / page 4 do not depend on gqa and exist.
- Native form: the packed templates already assert head 256, but the gqa-8 page-4 unit does not select a native prefill (the native launch switch covers the head-128 gqa-16 unit only), and the accumulate-once decode form is head 256 gqa 6 only. Matching int8 speed without the shim needs the native launch for this unit and a measurement of decode.
- Drafter: qwen4exp declares DFlash2 with the trunk's context, so over a packed trunk its group would get dtype U8 with no layout. It needs its own int8 cache, as the other packed plugins do (the existing option forces E4M3 at head 128 / gqa 4). This drafter's head geometry has not been read.
- Also to check while building: the QSA selection over a packed full group (wired for gqa 6 and 12, not run at 8), tree verify rows for n-gram drafting, and that packed groups stay resident (no KV stream writer).
- Harness: attn_bytes covers head 128, gqa 16, page 16; it needs a head-256, gqa-8, page-4 form and a gated-decode case.
- Memory: 10 full-attention layers, one KV head a rank, 516 B (int8) against 784 B (16/8) a token. For 1,048,712 tokens that is 5.0 against 7.7 GiB a card, about 2.6 GiB more, which displaces more experts to host memory. Arithmetic only, not measured.
- Gates, in order: unit harness against a double reference, output bytes native against shim, KL against the reference on the standard document set, serving speed with the extra displaced experts.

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
- RV9813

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
- 2026-12-04T05:04:45.613124+00:00 (updated-by): Updated: section:description

## Dual Helper Memory And Placement Design

Trunk routed payload per whole expert = 3*2048*512*(1+2/128)=3,194,880 bytes (~3.047MiB); 40*256 experts =30.46875GiB incl BF16 scales, excludes alignment/replicas. TP2 local shares each expert in half (256 aligned to group128) so offloading 50/75/90/100% saves up to 15.23/22.85/27.42/30.47GiB aggregate engine weight bytes only if both ranks actually omit the owned expert storage. Measure 25/50/75/90/100% static whole-expert placements, no numeric map before fit/latency. R9700 32GiB cannot assume 30.47GiB full fit after scratch; 6900 16GiB useful for tail where row/PCIe cost qualifies. Compare two XTX engines vs XTX+R9700 engines; helper VRAM not direct KV. Per-rank engine weights (trunk/shared/embedding/output/MTP, local expert slices), static scratch, state, page and reserve; helper full planes, layout/padding, arena, staging, inflight result and resident other; host per-rank pool + aggregate KV + snapshot + transfer and OS. Select max feasible min-rank active tokens under measured p99/TTFT/throughput constraints. Explicitly account optional backing only once physically. No forced full offload if bottleneck.
- 2026-12-04T05:04:53.744924+00:00 (updated-by): Updated: section:Dual helper memory and placement design

## Native Helper Integration And Verification

Inspected bc_moe_remote_block.h:87-109 legacy publish hardcodes E4M3 planes; new worker must consume native i8a8h as declared, never silently re-quantise FP8 or duplicate activation transforms. RUM19 F1 native quant issue and F2 selected loader then F3 expected-route completeness, native ctx, ticket done, partial chunk/exit/error; H4a both ranks same-model local/helper. Native GU full expert N1024 K2048 and down N2048 K512, group128 BF16 scale and FWHT128; local TP2 GU N512/down K256. Selected complete expert source by (layer,global expert,projection) not TP slice; prove layout offsets, codes and scale planes, dtype/stride and real row on gfx1201 and gfx1030 (libr2/native/r4d_moe.hip.rw:5-18 source candidate, not actual role proof). Exercise native activation preparation, gated activation, output basis, gather and local slot ordering. Route per token/top8 once, identical router IDs/weights per rank, mask both local slices for remote-owned expert, exact rank reduction adds full remote contribution once, including mixed local and two helpers, zero-routes, duplicate/missing/stale ticket, tails, split prefill, MTP separately. Shared expert remains native local. No new Runner, allocator, private weight layout, duplicate router or independent placement authority. RUM14 loader; RUM19 engine/worker; RUM17 admission; RCS27 code/row evidence; RHP12 independent gate.
- 2026-12-04T05:05:01.603371+00:00 (updated-by): Updated: section:Native helper integration and verification

## Static Offload Policy And Workload Matrix

After H4a eligible cells, propose candidate qwen35b-iq8r-tp2-2xtx-r9700.yaml then qwen35b-iq8r-tp2-2xtx-dualhelper.yaml via native managed schema, separate helper role architecture declarations, heat fixture from this model (not Flash-Next histogram), no automatic placement moves RHP13 hold. RHP09 native cost model: sample real routed workload phase, co-occurrence and max per-layer critical path; compare equal bytes head/tail vs capacity-aware and 1 helper vs 2. Prefer R9700 hot, 6900 cold only if measured service and shared PCIe topology support it. Measure 1/2/4/8 x 32K/128K/262144 with output reserve, 1/2/4M distinct retained-token workload under admitted host limit, mixed short/long prefill and decode with cache restores. Initial local baseline and H4a use same pinned RAD; later own conversion separately qualify model digest. For each case cold/warm route, p50/95/99 decode and TTFT, exact local/helper numerical comparison at equal cache counts, per-role weights/VRAM, route service distribution, host and TP traffic, cache restore/snapshot/eviction, tokens/s, per-step max helper, no swap/new errors. Compare at equal context and offered load before using extra capacity. RHP12/RCS27 thresholds and no regressions beyond baseline spread; no invented latency target. No fallback or live activation without explicit gate. Roll back matched native local YAML and bundle.
- 2026-12-04T05:05:09.742826+00:00 (updated-by): Updated: section:Static offload policy and workload matrix

## Checkpoint Acquisition And Conversion Receipt

Official Qwen/Qwen3.6-35B-A3B BF16 revision 345d467b117d1fd5eda9b879a5988de9ae5f47a7 (26 shards; repository 71926859142 bytes). Source config confirms 262144 native context, 40 trunk, 16Q/2KV H256, 16/32 GDN, 256 top8, width512, one MTP. Download job-11 PID2017602 to model store qwen3.6-35B-A3B/safetensors/<revision> uses size and upstream LFS SHA256 per shard, partial atomic rename, DOWNLOAD_VERIFIED marker; no overwrite existing RAD. Conversion job-12 PID2061339 waits marker and current measurement lease, bounded CPU OMP2, no GPU, plan-only then full conversion to task candidate partial, rad-info and output SHA before rename. Relative to configured work root, work/rsc34-q36-iq8r-345d467b holds script/receipt/logs. Converter build plan 2e7367ddc9e584ed0c8c84021eb98019 source slice 0f1438dc763c1b404af4b7a05baeddba upstream fe12b49a610b6b7f57f747a84369441a258fabe3; executable SHA256 070f3413829d088cc19da15df241c880726be8cfd43cccf589ab1e9980417540; recipe SHA256 4788f129c8452145305b979d776a40cad873453ec5530d6cebb056b29957e7e5 matches existing RAD published recipe. Installed runtime now 2041.15.1 different slice; qualify candidate on matched runtime, no claim binary equality. Initial job observation download active, conversion waiting; not completion. Source/index checks, independent tensor/codec sample, rad-info descriptor/planes and same-source BF16 KLD + real role gates before registration; MTP/vision separately. Do not overwrite existing pinned StillDeadcode file.
- 2026-12-04T05:07:05.270263+00:00 (updated-by): Updated: section:Checkpoint acquisition and conversion receipt
- 2026-12-04T05:07:52.034129+00:00 (updated-by): Updated (no visible changes)
- 2026-12-15T20:04:46.227819+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-15T20:15:41.906897+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T10:17:54.921021+00:00 (updated-by): Updated: section:validation
- 2026-12-22T10:17:55.029721+00:00 (state-transition): State: pending → completed
