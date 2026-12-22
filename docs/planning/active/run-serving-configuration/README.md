# RSC — serving configuration: native YAML, discovered and measured facts

Goal: one native Radiance YAML per deployment, closed x-bigcherry extensions, typed site/power policy YAML and existing C++ bc-serve owner. Native settings stay native; derived facts and measured data are not authored twice. No executable launch manifest, compatibility reader or second resolver. Current implementation still has the v3 launch envelope: S18 removes it in one coordinated cutover. RUM04's authored YAML migration is historical completed scope, not S18 acceptance.

Governing designs: [native YAML launch](../../../design/radiance-native-yaml-launch.md), [serving/config closure sweep](../../../design/radiance-serve-config-review-20261125.md), [upstream bump sequence](../../../design/radiance-bump-integration.md).

| Item | Owns | Dependencies / boundary |
| --- | --- | --- |
| [RSC01](../../completed/run-serving-configuration/RSC01.md) | Native option authority, closed BC/site/profile YAML, one explain/resolver | RSC12, PWR08 policy fields |
| [RSC12](../../completed/run-serving-configuration/RSC12.md) | Named full-file variants, native semantic checks, approved release roster | RSC01, RSP01; no inheritance |
| [RSC05](../../completed/run-serving-configuration/RSC05.md) | Physical selection, ordered visibility/ranks and provider coverage | RSC01, native matched parser |
| [RSC03](../../completed/run-serving-configuration/RSC03.md) | Measured resources/cache, fresh host/VRAM/pin checks | RSC05; RSC14 contention proof |
| [RSC06](../../completed/run-serving-configuration/RSC06.md) | Helper role/transport settings, generation, readiness and drain | RSC03/05, RHP09/11/12 |
| [RSC02](../../completed/run-serving-configuration/RSC02.md) | Existing owner, native online/offline entry, status/stop, power lifecycle | RSC01/03/05/06/12, PWR07/08 |
| [RSC13](../../completed/run-serving-configuration/RSC13.md) | AST callable guard audit | RSC02; independent |
| [RSC14](../../completed/run-serving-configuration/RSC14.md) | Host contention and early refusal/retry qualification | RSC03 and RSC11's one bounded retry |
| [RSC11](../../completed/run-serving-configuration/RSC11.md) | Single integrator: S17 residual proof and S18 native launch cutover | All above; MEN17/20/21, RSP01, PWR10, RHP12; WSL08 independently gates detached power |

Completed RSC04/07–10 obligations transferred to RSC11 are historical or residual acceptance, not duplicate implementation. S18 order: A contract/roster/callers, B measured facts/helpers/power, C native entry and caller migration, D shared representative installed acceptance and affected paths. Routine releases retain Gate E plus affected-path gates. Capture and run manifests may remain evidence only (WSL01). Live policy remains separately qualified (RHP09/11/12); calibration and derived kernel/lane settings stay with their existing owners. Every changed default passes the existing RHP12 cohort. No source or hardware qualification is implied by this index.

Post-baseline native serving consolidation is owned by [RUM16](../../completed/patching-radiance-upstream/RUM16.md) (former RSC29). RHP13 owns deferred dynamic placement accounting; RSC27 and RSC30 retain independent scope.

## Shared Radiance feature checklist

Use the [offline feature report](../../../guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
for a new model or config. The table below assigns test ownership. The CLI
renders the live inventory. No row grants runtime support.

RSC39–41 share one diagnostics path. Native Radiance owns effective options.
MRC06 captures the paired observations and verifies identity. MRC03 supplies
the startup snapshot. Reuse MRC09 providers for missing counters. Extend
the existing source and consumer together before adding any collection path.
Keep eligibility, startup, observed settings and device qualification distinct.
Continue adapter checks, measured comparisons and rollout under their original
owners. The offline report adds no serving process or alternate config resolver.

| Plan | Deliverable |
|---|---|
| [RSC39](RSC39.md) | One feature catalogue with upstream, BC, experimental and proposed providers |
| [RSC40](RSC40.md) | Offline model and config gap report for init and explain |
| [RSC41](RSC41.md) | Reusable qualification tests, config comparison and release coverage |

### How to onboard a model

1. Record the container, architecture and geometry, encodings, ordered cards,
   provider builds, target context, concurrency and workload. Start from
   [native config guidance](../../../../engines/radiance/configs/README.md).
   Treat a similar preset as an example. Run the checklist even if no preset fits.
2. For each capability record applicability and missing prerequisites. Inspect
   upstream, BC and experimental implementations before proposing new work.
   Prefer one shared capability with provider-specific constraints. A hardcoded
   model name or an inherited flag cannot establish eligibility.
3. Separate configured, admitted, observed and qualified states. A missing trace
   is unknown. A deliberate exclusion needs a reason. Keep one native YAML per
   candidate. Record the baseline, one-variable trial and evidence link outside it.
4. Group unresolved work by cause, including config omission, missing artifact,
   adapter support, per-rank kernel, numerical failure and missing measurement.
   Reuse the same issue for equivalent gaps across models. Prioritize correctness
   and admission, then capacity and throughput at the requested workload.
5. Publish what changed after the trial. Retain negative results and rollback
   controls. Re-evaluate affected rows when a pin, model pack, placement,
   provider, cache format or workload changes. A faster kernel alone cannot
   establish an end-to-end recommendation.

### First feature families and tests

The [Nano trials](../run-nemochonk-tp3/README.md) supply early fixtures.
Implement shared mechanisms once and keep geometry and semantics in adapters.
These are comparison targets, including experiments that can still fail.

| Capability and source | Reuse across models | Per-model check or smallest trial |
|---|---|---|
| Precision and provider selection, NCK02–03 | Weight, activation and output-head formats, quantization scales, native versus fallback rows | Inspect packed group boundaries on each rank and replay signed projections against the host oracle. |
| Independent TP ownership, NCK05–09 | Attention, KV replication, dense and shared FFN, recurrent heads, vocabulary, exact reductions | Verify complete coverage, intentional duplicates, alignment and zero owners. Compare two and three dense ranks without moving experts. |
| Cache and prefix reuse, NCK04/11 | Resident, mixed precision, host tier, pooled sessions, checkpoints and resume | Check matching readers and writers, recurrent state, cold fill, eviction, retrieval and last legal token. Compare quality at fixed placement. |
| Numerical tracing, NCK13 | Layer checkpoints, reduction order, logit margins, rank agreement | Compare a repeated reference and first divergent layer. Collect routing only on MoE and recurrent state only when present. |
| Pipelined prefill, NCK14 | Row tiling, communication overlap, mixed batches, fairness and scratch lifetime | Start with Qwen 27B and Nano. Confirm actual overlap, cancellation cleanup, TTFT and decode gaps. |
| Layer-major expert batching, NCK15 | Group routes across chunks using the existing span interface | Require routed experts and adapter participation. Count sorts and passes on Qwen4 MoE and Nano before combining with pipelining. |
| Load balancing and replicas, NCK16 | Time-weighted placement, heat and routing histograms | Replay representative routes with one owner per logical contribution. Measure duplicate memory, imbalance and transfer costs. |
| Remote workers, NCK10/17 | Helper admission, transport, combine, head and tail roles | Compare Flash-Next and Nano with actual transfer shapes, helper off/on and rank-local kernel checks. A helper-capable card need not support an engine rank. |
| Drafting, NCK18 | Common acceptance, verification, rejection, rollback and cost accounting | Separate MTP, adaptive depth, suffix, shortlist, partial proposals and DFlash2. Check checkpoint type, target taps, cache and verifier compatibility. Use Glimmer for a block-draft control. |
| Sparse attention, NCK19 | Scoring, top-k selection, shared KV and streaming tests for compatible sparse adapters | Exercise ties, page boundaries, scratch and host ring wrap. Derive k and cache geometry. Dense attention skips sparse selection. |
| External comparisons, NCK20 | Workload matching and isolation for any comparison engine | Match model, tokenizer, precision, placement and draft mode. Label mismatches. This is a test facility, never a serving option. |
| Release reuse, NCK21 and RUM64–67 | Keep feature identity through pin bumps, provider replacements and patch retirement | Diff eligibility, effective dispatch, evidence age and defaults before and after the bump. Flag lost paths even when compilation passes. |
| Serving lifecycle and modalities | Host and VRAM admission, power, scheduling, multi-model loading, vision placement, tool calls and streaming | Check supported roles, required artifacts, memory ceilings, restart, unload, framing and refusal paths independently. |

### Evidence and ownership

Join the [package catalogue](../../../reference/engines/radiance/ENHANCEMENTS.md),
[kernel catalogue](../../../reference/engines/radiance/KERNEL_CATALOG.md),
[platform feature registry](../../../../tools/bigcherry/core/feature_registry.py)
and [deployment guide](../../../guides/RADIANCE_EXTENSIONS.md) by stable feature ID.
The existing seven MRC03 entries describe admitted settings. Keep the snapshot
contract distinct from offline discovery and later device evidence.

For example, an MoE pack with an MTP head and no DFlash2 weights should report
MTP as a candidate pending verifier and kernel checks, DFlash2 as missing its
artifact, and expert transfer as untested until worker geometry is known.
A dense pack should skip expert work with an explicit reason. Neither case
should require searching other models' plans to discover these options.
