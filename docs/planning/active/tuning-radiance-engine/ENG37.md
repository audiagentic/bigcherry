---
id: ENG37
order: 44
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-30T21:38:10.799819+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 8. Qualify integrated experts on Hy4.1 and decide rollout

## Description

After ENG36. Coordinate with [HY01](../run-hy41/HY01.md). Preserve the best dedicated-helper lab build. Its 1M INT8 single-client retrieval took 1,579 seconds to first token. Short writing and code decode were 48.61 and 64.13 tokens/s. Those figures guide reproduction and must be remeasured on matching builds.

## Steps

1. [ ] Port only the model adapter and missing device rows. Check W4A8 packed signed codes, E4M3 activations, per-row scales, shared latent projections, indexed MLA, rotary and sliding state, RAM Engram lookup, DFly2.1 page selection and rank/vocabulary spans. Compare intermediate tensors and acceptance with the original BF16 Engram control where feasible. Keep existing HY01 prerequisites for TP2. Separate model quantization effects from scheduling.
2. [ ] Start with 32K, drafting off. Compare the dedicated-helper control, conventional whole-expert control and integrated executor. Try one R9700 attention owner first, then independent dense TP2 and TP3. Compare the drafter locally before splitting compatible layers. Refuse invalid head or vocabulary partitions. Check all ranks report the same checkpoint page lists.
3. [ ] Account for 71.35 GiB of routed experts. Dedicated helpers previously held 60.87 GiB before any dense allocation. Measure the actual deficit after co-location. Test bounded RAM misses and a separate R9700 expert pool. Keep Engram in RAM, weights as resident as possible, host KV off for the matched arm, INT8 KV and measured headroom. Log host swap, process swap and additional pinned copies. Halt on memory pressure.
4. [ ] Scale through 128K, 256K, 512K and 1,048,576 total tokens. Repeat cold 1,048,570 plus six retrieval with keys at several depths and a separate near-limit sustained decode. Save and restore exact prefixes, then switch away and back under pressure. At 4 and 8 clients verify the pool is shared, use unequal lengths and equal shares, and record admission beyond capacity. Do not infer eight full sessions from one pool.
5. [ ] Compare 512 and 1,024 prompt chunks, depth two and the best proven settings with lookup ablated. Rerun Qwen4, Flash-Next, Hy4.1 and existing serving regressions. Document settings, supported formats, measured limits and explicit fallback per model. Rehearse reverting the layout and runtime, including persisted caches. Use Gate E on the release candidate before any owner-approved default change.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

tools/lab/hy41, docs/evidence/2026-12-30-hy41-helpers, engines/radiance/components/{moe-remote,kv-cache,serving}, managed Hy4.1 graph hooks, layouts/radiance/test, HY01, RSC56, RUM57 and ENG29 inventory.

## Validation

Use ENG29 comparisons and HY01 quality, capacity and restore gates. Include the same 128-token writing and code tests at 1, 4 and 8 clients, three independent trials per group. Verify active kernels on every GPU and record failures by capacity rung. Include both short-context and near-full rates, time to first token and long decode stability. Never present a six-token answer as a long throughput run.

## Effort & Risk



## Standards



## Acceptance Criteria

Publish the supported-layout matrix, feature evidence, trade-offs, remaining blockers and tested rollback. Keep the existing winner wherever the new topology loses. No release recommendation until sustained correctness, safe memory limits, operational parity and a repeatable benefit are all demonstrated.

## Notes

Capacity pilot before qualification. Do not infer completion of ENG33 to ENG36. Single attention owner, two XTX ranks and a prequeued 6900 XT fit every expert at 32K with per-card budgeting. The no-helper screen was much faster at decode even with host weights. See docs/evidence/2026-12-30-integrated-hy41. Trunk only. Retain the prior dedicated helper build.

Capacity pilot before qualification. Do not infer completion of ENG33 to ENG36. Single attention owner, two XTX ranks and a prequeued 6900 XT fit every expert at 32K with per-card budgeting. The no-helper screen was much faster at decode even with host weights. See docs/evidence/2026-12-30-integrated-hy41. Trunk only. Retain the prior dedicated helper build.

In the separate 1M reservation trial with 168/172/172, per-card budgeting and no helper, the median writing rate was 37.81 and prefill 567.08 tokens/s. Initial weights in RAM were 20.18 GiB but pools reserved 61.32 GiB. System swap writes rose by 597.84 MiB and the tighter reserve was refused. Reconcile the admission floor against the actual post-KV spill and leave the RAM guard on. No full traversal or drafting on this arm. Retain the dedicated helper winner.

## Change Log

- 2026-12-30T21:38:10.799819+00:00 (created-by): Created by agent
- 2026-12-30T22:53:52.588398+00:00 (updated-by): Updated: section:notes
- 2026-12-30T23:20:31.810306+00:00 (updated-by): Updated: section:notes
