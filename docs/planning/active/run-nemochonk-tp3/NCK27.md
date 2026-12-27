---
id: NCK27
order: 0
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-23T20:18:45.761730+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: M
---

# NemoChonk pins about 65 GiB of host memory for experts that are already on the cards

## Description

The shipped layout `nemochonk-tp3-xtx` keeps every expert on its three cards, yet the engine pins a host pool sized as if none fitted. That memory is then missing for the RAM cache of conversations.

From one start on bc-radiance 2121.1.x with a cache of 1,048,576 tokens (2026-12-23 UTC, 188.54 GiB of RAM):

| | Value |
|---|---|
| Experts on the cards | all; no promotions, 37 host pool slots used on each rank |
| Host pool the launcher derives | 18,336 MiB a rank, 55,008 MiB in all |
| Host pool the engine reports | 21.52 GiB a rank, 64.56 GiB in all |
| Pinned by the process | 68.00 GiB |
| Weights that belong in host memory | 3.61 GiB (token table, vision tower) |

Found while reviewing the session limits (RSC48). It does not come from that change: the cache size was the same before it.

## Steps

1. [ ] Unit test that reproduces the wrong pool from the numbers above.
2. [ ] Report the resident experts of each rank in the engine's plan, taken from the final per-rank pools.
3. [ ] Use them in the launcher's pool calculation.
4. [ ] Card run: start, one long prompt, one image, 1 and 8 clients, against the same release without the change.

codex-nck13 implements after RUM73. bigcherry-3 reviews.

## Detailed Solution & Technical Design

**Cause.** The launcher derives `experts / ranks + host tables + 1,024 MiB`, unless the engine says that all experts are resident; then it derives 0. The numbers match exactly: 49,627,004,928 / 3 bytes + 1,536 MiB + 1,024 MiB = 18,336 MiB.

The engine never says so for this layout:

1. `bc_plan_memory_note` (patch rad0011) writes the plan with one expert budget for all ranks. For this layout that is 10.29 GiB, too small for 14.80 and 16.61 GiB of experts.
2. Only later does the engine give each rank its own pools: first upstream's step for uneven ranks, then `nano_resident` (patch rad0126). After it, every rank holds all its experts.
3. `p1_producer.cpp` calculates `unowned_expert_resident_bytes` from the plan of step 1, so it finds that they do not fit.

**Change.** Report both the local payload and its guaranteed resident bytes from the final rank split.

- Compute it with the same function that sets the pools, called from both places. No second formula, and no model name in the launcher.
- All ranks resident: pool 0, as on other layouts whose experts all fit. The engine adds what the token table and the vision tower need.
- Follow-up for partial residency: the pool is one number for all ranks, so it must cover the rank with the most experts off its card.
- The number is missing (older engine): today's calculation.

### First implementation after RUM73

The first uncapped 8,192 MiB measuring start reached the final rank split. Its R9700 log reports 18,385 MiB of weights and 12,413 MiB of KV with a 1,243,772-token target. The launcher then requested 18,336 MiB of host pool per rank. The second measurement left the R9700 only 1,756 MiB of weights. The larger common KV floor T prevents nano_resident from fitting all expert weights beside that cache. This answers the question about whether measurement reaches the split. Keep the explicit budget until the uncapped launcher passes the same checks.

Land the all-resident case first. In rad0011 preserve each rank's WeightFootprint expert payload and the cost to hold all experts computed by expert_vram_floor(wf, 0), alongside g_rank_expert_unit_bytes. At bc_plan_memory_note_ranks use the final rank weights pool and that rank's statics. Keep expert_plane_bytes unchanged. It expresses possible ownership, which can exceed the amount actually allocated.

Use a pair of optional fields on each GPU record, engine_expert_bytes and engine_expert_resident_bytes. In the first implementation the latter is a conservative lower bound. Report the full payload only when the complete allocation including spare slots fits, otherwise zero. This avoids estimating partial ownership from heterogeneous units. Values must be nonnegative ordered integers, with resident no larger than payload and payload no larger than the rank's measured demand when fully held. Require the pair on all ranks or none, reject partial pairs, check byte arithmetic for overflow and retain ordered PCI address validation. When all fields are absent read the previous record as before. Change the measurement identity with the engine and check replay of a new receipt.

### Sealing and serving

The authored pool is the initial measuring value. An engaged optional containing zero is a valid result and triggers remeasurement. The engine budgets pinned host tables separately, so zero means zero for expert overflow. Each round must use its own authenticated rank receipt. Bind it to the measured layout, ordered devices, cache request and plan identity. Do not carry the first round's full-residency decision into the second. The existing round bound still applies.

In manifest_writer.cpp allow the common expert allocation below the floor only with the same final receipt proving full residency on every rank, no helpers and usable tokens covering the stated cache or, when absent, one full session. Retain that proof for replay. At seal or live startup, missing or invalid proof for the zero expert pool triggers today's larger pool calculation and one new measurement. Keep the larger pool for the rest of this start. Warn with the card, required and available bytes or tokens, and replacement pool. Stop only if the ordinary pool cannot run either.

After the final live split and before loading weights, the engine stops that attempt with a named zero_pool_proof_failed reason and the shortfall. In session.cpp extend the stored-plan retry near lines 1511–1516 and 1680 to fresh plans. Both paths share the same one-retry budget with sealing. Invalidate the zero-pool receipt, disable the residency shortcut and restart bc-serve's engine child with the newly measured plan. Recheck these locations after RUM73.

## Code Samples & Guidance

```text
for each rank in the measured BDF order:
    payload = footprint.experts
    need = checked_add(rank.statics, expert_vram_floor(footprint, 0))
    held = payload if checked_mib(rank.weights_mib) >= need else 0
    write(payload, held)

if receipt has no new fields or helpers present or dense:
    use existing calculation
else if every rank has positive payload and held == payload:
    unowned_expert_resident_bytes = unowned_expert_bytes
else:
    keep conservative partial-ownership calculation

apply existing pool derivation
remeasure if the requested pool changed, including a change to zero
required_tokens = stated_cache_tokens if present else full_session_tokens
proof = current_receipt_matches and no_helpers and routed and all_ranks_hold_all
for check in [seal, live_split_before_weights]:
    if routed and no_helpers and expert_pool == 0:
        if not proof_at(check) or usable_tokens_at(check) < required_tokens:
            signal zero_pool_proof_failed(card, bytes_or_tokens)
    else:
        apply ordinary floor and placement checks

on zero_pool_proof_failed:
    if retry_used: stop_with_shortfall()
    retry_used = true
    invalidate_zero_pool_receipt()
    disable_resident_shortcut_for_this_start()
    plan = measure_once_with_ordinary_host_pool()
    warn(card, bytes_or_tokens, plan.host_pool)
    seal_and_start_with_ordinary_checks(plan)
```

## Files

`engines/radiance/patches/rad0011_plan_memory/`, `engines/radiance/patches/rad0126_nck06_nemochonk/`, and in `engines/radiance/components/serving/`: `v2/p1_producer.cpp`, `v2/p1_measurement.*`, `v2/s8_rules.*`, `contract/serving.toml`, with their tests.

## Validation

Check old records, partial field pairs, invalid byte ranges, overflow, ordered PCI addresses, helper layouts and equal splits. Missing data retains today's calculation. Use the measured 10.3 GiB common allocation and 16.61 GiB floor. A complete matching receipt permits zero including a positive authored pool becoming zero. Check host-only tables are added once. Test explicit and implied token budgets at the boundary and one page short.

Inject a short rank separately at seal and at live startup, on fresh and stored plans. Also inject a missing proof and stale first-round proof. Each must produce one new measurement with the larger pool, one warning naming the card and bytes or tokens, and a successful start. Assert no return to zero, no reuse of the invalid receipt and no weight load on the failed live attempt. A second failure stops.

Repeat through bc-serve with the explicit budget and without it on the same pin. Record both measurement rounds, final pools, actual slot counts, pinned host memory, cold and returning 32K, greedy outputs, decode at 1/4/8, near-limit retrieval and an image request. Stop on a remeasurement loop, a short pool, any unexpected transfer, quality mismatch or repeatable decode loss.

The combined #3680 calibration with the #3710 budget and four-piece pin on build 1091e756 used a 15,608 MiB RAM tier, 526 checkpoint slots (15.51 GiB) and 95.92 GiB pinned by the process. The host pool was 21.52 GiB per rank including tables. The potential saving is 55,008 MiB (53.72 GiB), before reallocating any freed memory. Record the same counters after the fix.

## Effort & Risk

Medium. The risk is a pool that is too small: an expert that does not fit then has no place and the start fails or stalls. All-resident is therefore taken only from the final pools, never from an estimate.

## Standards



## Acceptance Criteria

- `nemochonk-tp3-xtx` pins no more than its host tables, staging and checkpoints need. The expected gain is about 54 GiB.
- Output is identical and speed is unchanged.
- No other shipped layout gets a different pool, unless its ranks are uneven and the reason is recorded here.

## Notes

### Immediate residency correction, 2026-12-24

Restore kv-cache-tokens 1,048,576 pending the per-rank fix. Keep eight sessions, no max-model-len and the model maximum of 1,048,576 per session. Two leased stock starts with fresh bc-serve measurement stores on build 1091e75649c0236e09e6569ee2dfc1fa used the same 164/164/184 placement, BF16, host KV off and no exchange pin. Both raised the requested 8,192 MiB host pool to 18,336 per rank. Each cold 32,768-token completion generated one token with none cached.

| Layout | Usable shared tokens | R9700 usable slots of 5,336 | Cold seconds | R9700 promotions / demotions |
|---|---:|---:|---:|---:|
| Main at 0a3a01eb5 | 1,991,792 | 121 | 44.69 | 851 / 940 |
| Restore the shared budget | 1,048,640 | 5,336 | 9.34 | 0 / 0 |

Counters cover the full starts. Main also served an immediate repeat with 30,720 cached in 2.82 s. The corrected start reported every rank resident and zero staging or transfers. Its per-rank fit target was 1,243,772 before the explicit budget constrained allocation. The uncapped launcher's common token floor prevents the resident split when the enlarged host pool allows more KV than fits beside all experts. The earlier 1,243,872 result used a direct engine start with an 8,192 MiB pool. The launcher and direct runs are different configurations.

Of the 22 surviving layouts from #3632 all passed native explain. The six dense layouts have no expert spill. The ten Flash-Next layouts state 524,288 shared tokens and five Qwen4 layouts including two candidates state 1,048,576. Only NemoChonk lost its explicit budget. The [session limits inventory](../../../evidence/2026-12-24-session-limits/README.md) records partial residency for several Flash-Next and Qwen4 layouts. Those records cover different builds and cache sizes. This screen does not establish fresh GPU residency on every layout. Keep NCK27 open for the per-rank pool correction.

The first implementation is limited to proving full residency for all ranks of an engine-only layout. The per-rank partial overflow rule remains a follow-up. RUM73 lands first. The release uses the explicit budget from #3710.

2026-12-25. One remaining step: the PR of steps 1 to 3 with its card start, bigcherry-4. About 54 GiB of host memory is pinned for nothing in a shipped layout, so this is a defect and not a study.

2026-12-27: a first version of the per-rank count (step 2) exists, not reviewed or merged: [diff](../../../evidence/2026-12-27-unmerged-branches/nck27-resident-experts.diff).

## Change Log

- 2026-12-23T20:18:45.761730+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T10:06:58.731443+00:00 (updated-by): Updated: section:notes
- 2026-12-24T10:22:46.661792+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-24T10:23:12.777766+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-24T10:26:19.138106+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-24T10:47:50.529177+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-24T10:51:15.149755+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-25T10:19:12.775069+00:00 (updated-by): Updated: section:notes
