---
id: ENG34
order: 41
plan: tuning-radiance-engine
state: in_progress
created-at: '2026-12-30T21:37:39.659752+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# 5. Choose TP3 attention ownership and reduce synchronization

## Description

After ENG33. Add the R9700. Compare against the existing Qwen4 86/86/84 layout. Hy4.1's earlier whole-expert control spent about 82–83 ms per profiled step inside XTX all-reduces. Time inside a collective includes late arrivals. Identify the cause before changing transport.

## Steps

1. [ ] Add unequal FFN, vocabulary and whole-expert shares. First match production ownership, including Qwen4's existing no-cache rank. Then try independent attention and dense groups where the model supports them. Exercise one attention owner, two owners and normal TP3. Keep Qwen4's recurrent state, rotary geometry and draft dependencies explicit.
2. [ ] Give the cache-owning coordinator responsibility for page indices and window checkpoint lists. Validate each group belongs to the right physical rank through rank permutations, zero-head peers, prompt tails, reuse, save, reload, eviction and cross-layout refusal. Prevent the Hy4.1 failure where a zero-head leader supplied no pages to a 33-page snapshot.
3. [ ] Measure time of last arrival, transfer and release by layer. Compare existing collectives against a single activation fan-out and weighted return to the next consumer. Avoid full hidden-state copies when a common latent projection commutes with the sum. Prove bias, scale, residual, norm and rounding placement before moving any operation.
4. [ ] Measure exact pinned-host staging, topology-aware chunking, double buffering and direct peer transfers only for supported pairs. Compare PCIe traffic against compute saved. Test leaving small dense products local, tensor-splitting only measured expensive products, and selecting a different split for prompts and decode without duplicating unbudgeted weights.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/{libexchange,kv-cache,serving,moe-remote}, patches rad0016–20, rad0029, rad0076, rad0133 and rad0153. See docs/evidence/2026-12-30-hy41-helpers/operations.tsv and RSC69.

## Validation

Use ENG29 with only one topology difference per pair. Verify per-rank KV bytes and actual tensor spans, numerical parity, missing-peer and single-owner failure handling. Report waiting separately from transfer, compute and wall time. Run a prompt long enough to create and restore several window checkpoints.

## Effort & Risk



## Standards



## Acceptance Criteria

At least one verified TP3 schedule and its fallback have recorded timing and capacity. Any zero-head configuration must pass checkpoint restore or be explicitly refused. Do not promote a split that merely reduces memory and loses speed.

## Notes

Qwen4 TP3 86/86/84 native 147.06 writing, routed lane 134.64, inline transfer 147.07. The two queue arms matched 14 texts and all first-token score sets. More R9700 experts gave 151.24 at 48/48/160 but changed 12 longer replies and cost cold retrieval time. Keep original placement. Rank timings and outstanding checkpoint and independent ownership gates in docs/evidence/2026-12-30-integrated-hy41.

## Change Log

- 2026-12-30T21:37:39.659752+00:00 (created-by): Created by agent
- 2026-12-30T22:48:48.280838+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T23:23:34.467423+00:00 (updated-by): Updated: section:notes
