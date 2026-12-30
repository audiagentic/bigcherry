---
id: ENG36
order: 43
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-30T21:38:10.638227+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 7. Restore drafting, concurrent serving and operational parity

## Description

After ENG35. Run the complete feature inventory against Qwen4. Preserve old layout defaults, settings diagnostics, calibration identities and recovery behavior. The unit of qualification is a model, format, topology and workload together.

## Steps

1. [ ] Restore DFlash2 first on its proven geometry. Compare off, supported fixed depths and adaptive depth. Test head-local versus split dense draft work, uneven vocabulary correction, proposal/verification concordance, lookup-only and hybrid lookup, adaptive shutdown, checkpointed draft windows and rollback after rejection. Keep unsupported combinations explicit. Couple sampling only under its own quality test.
2. [ ] Run clients 1, 4 and 8 with distinct prompts, synchronized arrivals and staggered mixtures. Sweep short lane sizes against actual verification widths, including sub-batches straddling a boundary. Trial changing buckets by active routes, a dedicated low-latency queue, and batching the same expert across clients under a wait cap. Bound starvation and cancellation delays.
3. [ ] Compare large prompt grouping with pipelined prompt pieces. Overlap the next independent chunk or request with outstanding expert transfers. Test long prefill beside continuous decode with scheduler protection on and off. Track token gaps and fairness as well as aggregate speed. Include cold and shared-prefix requests as separate cases.
4. [ ] Exercise prefix reuse, host KV limits, checkpoint and draft rollback, reload, model switching, on-disk save, park, restart, disconnect, drain and deliberate faults with pending work. Validate tools, thinking controls, multi-turn responses and vision where supported. Check power save and wake, controller ownership, topology and memory receipts, diagnostic capture/replay, policy on/off and cache invalidation after layout changes.
5. [ ] Review every ENG30 feature row. Mark proven with evidence, replaced with equivalence proof, inapplicable with a reason, or blocked with an owner and test. Recheck unchanged standalone deployments. Take a representative Flash-Next smoke comparison to expose accidental Qwen-specific interfaces before the Hy4.1 port.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/{scheduling,serving,kv-cache,moe-remote,recorder}, rad0020, rad0028, rad0142, rad0148–49, rad0153, ENG22–28, RSC44, RSC56, tools/lab/radiance/gate-e.sh and comparison_gate.py.

## Validation

Run ENG29 with independent prompts and fixed output counts. Include mixed lengths, a slow or cancelled client and a long soak with changing expert demand. Verify all clients make progress. Measure time per proposal and verification, accepted tokens per step, lookup contribution, per-client throughput distribution, worst gaps, TTFT and memory peaks. Confirm safe recovery from stale generations and no leaked device memory.

## Effort & Risk



## Standards



## Acceptance Criteria

No applicable shipping feature is unaccounted for. Pass the supported feature combinations and negative tests with a documented fallback. Only candidates with a demonstrated benefit or a specific unresolved Hy4.1 capacity question advance.

## Notes

## Change Log

- 2026-12-30T21:38:10.638227+00:00 (created-by): Created by agent
