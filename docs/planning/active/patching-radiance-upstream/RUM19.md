---
id: RUM19
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T05:03:46.747290+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P0
---

# Migrate remote expert helpers to shared native Radiance execution

## Description

Owner correction 2026-12-02: helpers must execute native Radiance expert graphs, not maintain a parallel expert implementation. RUM19 is the P0 migration delivery item under master RUM16. One source of truth for expert encodings, operator declarations, activation preparation, layout/materialisation, kernel resolution and execution. Both native engine and helper consume it; engine upgrades automatically flow to helpers after matched-bundle admission; shared kernel improvements benefit both eligible roles. BC owns transport, topology, queues, ownership and exactly-once integration only. RUM14 owns native loader seam; RUM17 owns model/role qualification. No second engine implementation, model parser, format registry, dispatch table or allocator. No new format in legacy Runner; temporary compatibility solely to protect qualified baseline and rollback.

## Steps

H0 audit exact installed and candidate pins, native Builder/Program/Ctx, Registry/resolver, MoeQ routed subgraph and tests/host_experts_test.cpp. Inventory all helper compute/loader/format/activation paths and actual shared plugin rows, record deletion register. H1 prove smallest native expert-only declaration/issue context with external routed IDs/weights, no full model, duplicate router or KV. Prefer existing entry points; otherwise move/extract routed compute from MoeQ so both callers invoke it. H2 use RUM14 shared native materialiser and per-destination native row/layout/footprint receipts; prove whole expert vs rank shard. H3 static Flash-Next W4 handoff through native context; same ticket, generation, stream/lane and gather contract. H4 qualify Qwen IQ8R then DeepSeek text IQ2 under RUM17/RCS27, not separate custom format paths. H5 retire legacy compute, format registry, loader and E4M3-only mailbox dependency after parity/latency and rollback gates; port useful optimisations into native rows. H6 upgrade/rebuild test proves shared source and capability refresh. Preserve deferred RHP13 and adaptive hold.

## Detailed Solution & Technical Design

Current duplication: arch/common/rad_block_moe_q.h MoeQ::format_of/declare/pass (native format, per-projection dtype, a_group, BF16/GGML/INT8, GatedQuant and native moe_gemm_q); helper experts.cpp/moe_backend.h, moe_remote_gpu.h Runner::set_weight_format/find/plan_weight/load/launch construct their own descriptors, select w4/fp8 rows by name, prepare planes and issue independently. bc_moe_remote_block.h:89 declare_publish forces group128 E4M3 even when local rotated INT8, adding conversion. archs.yaml stale block FP8 capability. Native Builder::finish, Program, Ctx::issue and host_experts_test.cpp already exercise native block declarations, but standalone GPU expert context not yet proven. Establish a native routed-expert subgraph with external route subset, full-width local weights and per-projection declared format; use native context/registry, not a second manually issued sequence. Leave engine router/shared/protected/norm/HC and TP combine where they belong. No full-engine replication, extra route selection or duplicate contribution. Keep legacy baseline matched and inert rollback until RHP12 passes.

## Code Samples & Guidance



## Files

Native core/build/rad_build.h, core/rad_core.h, core/runtime/ctx.h, issue.cpp, Registry/resolver, arch/common/rad_block_moe_q.h, GatedQuant/ActQ, tests/host_experts_test.cpp. RUM14 engine_bringup. BC moe-remote/{moe_remote_gpu.h,moe_backend.h,moe_lane*,worker_residency*,worker_move_slots*,r3_moe_worker.cpp,moe_remote_shm.h,moe_mailbox_ops.hip}, serving/experts.{h,cpp}, archs.yaml; rad0002, rad0012, rad0046, native kernel providers.

## Validation

Card-free native declaration and row/operand/layout receipts; per-arch capability refusal before reserve, draft/shared/protected exclusion, RUM14 weight oracle. GPU: same-checkpoint, same-ISA identity where required, RCS27 independent row oracle, TP exactly-once, paired frozen-map and mixed-row prefill/decode, queue concurrency, resource peaks and cancellation. RHP12 strict existing gates and rollback. Two matched compositions prove a changed native row or supported encoding is consumed by both roles without a helper mapping; one shared kernel improvement exercises both roles.

## Effort & Risk

High coupling: native MoeQ mixes route/scatter, weight tables, shared/protected branches, TP/norm/HC, row policy and expert issue. The proof must isolate external routed compute without altering arithmetic/order or forcing whole-engine replication, and preserve prequeued lanes and memory residency. If native standalone execution cannot be expressed, design the smallest core-owned reusable declaration/issue seam; stop for review before creating another executor.

## Standards

Mandatory native-first reuse: move and delete rather than copy. Model and format changes live in shared native declarations/providers. Helper kernel improvements registered in those providers and available to eligible engine roles. Transport-specific operations retained only for transport semantics. Native physical allocators and existing epoch remain authoritative. Minimal reviewed upstream seam if essential, no new model-specific backend or duplicate ABI. Preserve existing release carry and owner holds.

## Acceptance Criteria

Both roles execute the same native expert operator declarations through native resolution/runtime. One format/activation/layout/materialisation source; no active legacy helper compute, format switch, hand-authored loader or forced FP8 conversion. Actual provider capability replaces format allowlist; retire obsolete block-FP8 weight claims and dead paths after consumer audit, preserve live FP8 KV/scale/activation. Deletion register, actual ABI/rows, W4 baseline and eligible IQ8R/IQ2 qualification, explicit unsupported reasons. Retain transport and exact-once epochs. Upgrade and shared-kernel tests prove bidirectional reuse. RHP12/RCS27 pass; no waived holds.

## Notes

PR #2045 is a legacy offline preflight correction, not migration completion; review against H0, retain evidence, no format extensions. IQ8R and IQ2 verified downloads and parser-only checks. FP8 historical file not a required execution target. RUM19 gates all new remote formats and final helper migration; offline work and existing baseline tests can proceed independently.

Migration of the compute architecture is mandatory; lack of an eligible DeepSeek/RDNA2 native row blocks only that cell, not Qwen or W4 cutover. Do not bypass RHP12 or declare a refused cell qualified. Engine upgrades propagate native functionality through the matched rebuilt bundle, not mixed-version ABI loading. Actual row selection may differ by architecture and shape.

## Change Log

- 2026-12-02T05:03:46.747290+00:00 (created-by): Created by agent
- 2026-12-02T05:04:35.433232+00:00 (updated-by): Updated: section:description
- 2026-12-02T05:04:43.576407+00:00 (updated-by): Updated: section:steps
- 2026-12-02T05:04:51.455272+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T05:05:15.050382+00:00 (updated-by): Updated: section:validation
- 2026-12-02T05:05:23.114672+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T05:05:31.536319+00:00 (updated-by): Updated: section:files
- 2026-12-02T05:05:39.418113+00:00 (updated-by): Updated: section:standards
- 2026-12-02T05:05:47.305786+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:11:13.403746+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:11:21.350784+00:00 (updated-by): Updated: section:effort_risk
