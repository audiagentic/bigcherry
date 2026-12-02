# Native helper-first readiness review — 2026-12-02

Review base 9020a5ca9; installed bc-radiance-2041.3.0, upstream fe12b49a610b6b7f57f747a84369441a258fabe3 (ABI46), composed ABI47, slice 0f1438dc763c1b404af4b7a05baeddba. Native source checked through git show/grep HEAD in materialisation 9920e79817bde217dda7682711f3c2fc. Static review only, no GPU/build/runtime changes. Prior patch audit: 34 installed patches, 81 tracked changed files, 3618 inserted/2235 deleted lines, 27 added files (5467 lines); not deletion estimates.

## Native interface proof and limits

| Need | Source contract | Decision |
|---|---|---|
| Plugin extension | docs/PLUGIN.md, ABI rad_abi.h; kernel/architecture/quantiser | Reuse public rows, layout, constraints and tuning |
| Host native runtime | tools/CMakeLists.txt:24, whole rad_core; root CMakeLists.txt:364-371 exports ABI only | Matched-source native helper host; not stable external core SDK |
| Declare expert graph | tests/host_experts_test.cpp:200-210, real MoeQ declaration | Start here; host declaration only, may skip missing op |
| External step body | tests/runtime_test.cpp:257-281, CtxDesc/arch_step, Ctx::run_step | Reuse existing step driver; actual rows needed, not fake fixture |
| Routed subgraph | arch/common/rad_block_moe_q.h:2190-2265,2380 onward | Extract only native routed arm, preserve table classes, gather/TP/shared semantics |
| Selected loading | engine_bringup.cpp:3708,4305,4358,4721 | Existing static loader helpers, RUM14 minimal reusable seam |
| Streams/events | docs/PLUGIN.md section 5, abi/rad_device.h:55,68-69 | Native AQL queue, not hipStream_t; native event/lifetime bridge |
| External owner | core/rad_core.h Tier/Site; three public plugin kinds | No public remote owner contract found; keep minimal rad0002 handoff |
| Pass replay | core/runtime/ctx.h CtxDesc.record_passes; tests/runtime_test.cpp:257-281 | Disable recording until external request/route/epoch identity is keyed; measure cost |
| RDNA3 providers | libhalo/halo_rows.cpp:12124,10131; libr3d/r3d_rows.cpp:3385 | Source gfx11/IQR support, not installed/qualified; compare only necessary rows now |

Use existing device, registry, allocator and graph contracts. No second expert ABI or provider registry. Preserve external route identity, generation, lane lifetime, cancellation, exact TP result placement and budgets. H1 actual native execution proof before new core hooks.

## Model admission

DeepSeek assembled receipt: SHA256 77c5d2e021af59e374e368a8b1f05d145bb4f1a2fe6f687c64e39236b167cfb0, 278197639056 bytes. Qwen IQ8R receipt retained. Draft PR #2045 inventory/parser tests are evidence, not shipped code. deepseek41.cpp:582-585,1551-1554 and MoeQ:786 refuse retired formats; native IQ2 BF16 rows in libr4d/r4d_ds41_ggml.inc:135-175. Spec=0 and vision off need actual graph proof excluding MXFP4 DSpark. Parser success is not capacity or inference proof. W4 and IQ8R independent of DeepSeek. No retired block-FP8 positive execution gate.

## Delivery boundaries

A: RUM19 H0/H1, RUM14 selected helper materialisation, H2 transport, H3 static W4, H4 IQ8R then IQ2 text as independently eligible, H5 remove active duplicate executor/loader/format mapping, H6 matched-upgrade/shared-kernel proof. RUM17 native local admission in parallel; RCS27 and RHP12 applicable static gates; only minimal required provider row changes. Live moves off. Static release per supported model/role, no claim full plan closed with outstanding requested cells. Keep qualified old bundle rollback.

B later: RUM16-S serving contraction; RCS29 broad libhalo/libr3d vs owned rows and private symbol cleanup (RCS15-18 historical nonadoption retained; KAB01 existing A/B); RHP01 extended observation, RHP11 dynamic failures, RHP12 moving cohorts, RHP09 adaptive policy. RHP13 deferred measured-need/owner gate. C later: unrelated TP/prefill/KV/tuning/diagnostic patch reduction and optional shared transfer admission. Existing RSC30 and release work independent. No new umbrella; existing thresholds and safety holds retained.

Review decisions incorporated through Planning API in 12 existing items. No GPU tests; H1 actual native subgraph and model fit remain unproved. No implementation claim.
