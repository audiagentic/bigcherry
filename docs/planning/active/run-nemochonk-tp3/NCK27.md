---
id: NCK27
order: 1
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

### What is left, in the owner's order: place 1 of 6 (28 December)

1. Part B, one pull request (bigcherry-4): the RAM cache is sized by the final split between cache and experts. Steps 1 to 3 are written; step 4 is one start against part A with 1 and 8 clients.
2. The item closes with it.

### All steps

**A. An unstated cache: experts first by default, or KV first by setting (owner, 27 December). First, and on its own.** For every expert model. Design: "Part A" below.

- [x] A1. The rule of rad0144 for unequal ranks, with its tests. No cards. bigcherry-4. S to M.
- [x] A2. The setting `kv-cache-priority: experts-first | kv-first`, engine option and layout key, with its tests. No cards. bigcherry-4. S.
- [x] A3. Card starts: Validation, Part A. bigcherry-4.
- [x] A4. Remove `kv-cache-tokens` from `nemochonk-tp3-xtx`. Done with NCK25 (#3908), for the split 214/214/84 only.

**What the owner wants of production** (27 December): three cards, every expert on them, and all the memory left goes to one cache that the eight clients share. The layout has this since #3908: with 214/214/84 and the 16/8 cache both starts, live and from the stored plan, held 2,665,024 tokens with every expert resident. Other splits need no stated size since part A.

**B. The host memory pinned for nothing.** After A. The steps as before:

1. [ ] Unit test that reproduces the wrong pool from the numbers above.
2. [ ] Report the resident experts of each rank in the engine's plan, taken from the final per-rank pools.
3. [ ] Use them in the launcher's pool calculation.
4. [ ] Card run: start, one long prompt, one image, 1 and 8 clients, against the same release without the change.

bigcherry-4 implements B after A. bigcherry-3 reviews.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

Part B uses production nemochonk-tp3-xtx at 214/214/84, BF16 keys and INT8 values, host-pool-mib 8192, host-kv-mib auto and no fixed cache size. Treat the initial host pool as a measuring value. p1_producer.cpp currently derives residency from the common allocation. Pass each final rank's payload and guaranteed resident bytes from the actual split into the receipt. s8_rules.cpp may choose zero only on a complete matching proof, with no helpers and enough tokens for the request or one full session. Unknown, short or inconsistent ranks keep the existing pool. Apply exactly the same proof at manifest_writer.cpp's expert_floor check. Preserve host table allocations.

At seal or live start a failed zero proof must cause one new measurement with the larger pool and a warning naming the rank and shortfall. Disable the zero choice for the rest of that launch. Exercise fresh and stored plans and bound the second failure. Include the 10.3 GiB common allocation versus 16.61 GiB floor fixture, a missing field and a short final rank. One production start should show the same cache capacity and full residency, zero expert transfers and actual pinned host memory, RAM KV and checkpoints. Compare against the same layout and report the measured saving. About 54 GiB was estimated on an older split. Update the model page, memory planning reference, plan receipt description and rad0011/rad0126 evidence.

## Detailed Solution & Technical Design

### Part A: experts first on uneven ranks

**What happens today** (2130.4.0, R9700, 5,336 experts):

| Stated cache | Tokens the start gets | Experts of the R9700 on its card |
|---|---:|---:|
| none | 1,989,789 | 121 |
| 1,048,576 | 1,048,576 | 5,336 |
| 1,245,184 | 1,245,184 | 2,634 |

The most that fits beside all experts is 1,241,756 tokens.

**Cause.**

1. The rule "experts first" exists: `vram_experts_first` in rad0144 (RSC53), on main since 2130.4.0. It asks for the same experts on every rank. This layout splits them 164/164/184, so it is left out.
2. The common split then runs alone. It gives the experts what the host pool cannot hold and the cache the rest. The launcher measures a second time with a host pool of 18,336 MiB instead of 8,192, so the experts' share falls and the cache's count `T` rises to 1,989,789.
3. `nano_resident` (rad0126) prices each rank with all its experts and does find 1,241,756 tokens. Its next line, `target = max(target, T)`, is there to keep a count that was rounded up by a few tokens. Here it raises the target far above what fits, the R9700's cache cannot be sized, and the function returns without a change.

So the size of the host pool decides whether the experts stay on the cards. It must not.

**The setting.** `kv-cache-priority`, engine option `--kv-cache-priority`, one value for the whole start:

| Value | With no cache size stated |
|---|---|
| `experts-first` (default) | Every expert on its card, the cache takes the rest. If they do not all fit beside the least cache: one session, and the experts take the rest |
| `kv-first` | The split without the rule: the cache takes what the experts' floor leaves |

A stated `kv-cache-tokens` wins over both; the start log then says that the setting has no effect. A model without routed experts ignores it, also with one log line. The setting is part of the measurement's identity: a stored plan made with one value is not used for the other. It follows the way other options reach the engine (`contract/serving.toml`, the `Config` member, help text, generated field pages).

**One rule, in rad0144.** `vram_experts_first` stays the only place that decides. It gets the facts of every rank instead of one pair of numbers:

- `all[i]`: the experts of rank i with the mover's spare slots; `least[i]`: the smallest cache that will do on rank i, both as today.
- `elastic[i]`: the memory for experts and cache of rank i alone, from `vram_budget_trial` with that rank's facts only.
- **fit**: `all[i] + least[i] + 2 MiB <= elastic[i]` on every rank.
- **tokens**: the least, over the ranks, of the tokens that fit in `elastic[i] - all[i]`; not above `max-num-seqs` times the session length.

What it does with the answer:

| Case | Action |
|---|---|
| `kv-first`, or a stated size, or no routed experts | nothing, as before the rule |
| Does not fit | the cache does not lend and keeps one session, on equal and on unequal ranks (as rad0144 does today) |
| Fits, equal ranks | today's change of the facts; same pools as today, to the byte |
| Fits, unequal ranks | the common split cannot say it, because it takes the largest expert share and the largest cache of any rank together. The rule hands `tokens` to the per-rank step, and every rank gets all its experts and a cache for that count |

**The per-rank step** is what `nano_resident` does today. It stops choosing a target of its own when the rule gave one:

```text
if rule.fits and ranks are unequal:  target = rule.tokens        # T is not looked at
else:                                as today, for a stated size
```

It must arrive at the same room as the rule. Today it adds the named headroom, the arena savings and the MiB lost in rounding to the common pools; the trial of one rank alone should give the same. Prove it on the recorded facts of this layout: 1,241,756 tokens from both. If they differ, the rule uses the per-rank step's sum, and there is still one sum.

**No model name.** The per-rank step runs only for `arch_id == "mistrallarge5"` with three ranks. The facts that matter are: `expert_tiered`, more than one rank, and ranks that differ in experts or in cache cost. Use those, with vectors in place of arrays of three. For a stated size, list every layout in `layouts/radiance` whose split changes by this. If one changes, keep the old condition for stated sizes, say so here, and merge the rest.

**Not in Part A:** the host pool stays at 18,336 MiB a rank. Part B removes it. Part A makes B simpler, since the pool no longer changes the cache.

### Part B: the host pool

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

Part A: `engines/radiance/patches/rad0144_rsc53_experts_first/`, `engines/radiance/patches/rad0126_nck06_nemochonk/`, `engines/radiance/components/serving/contract/serving.toml` with its generated pages, `layouts/radiance/README.md`, `layouts/radiance/production/nemochonk-tp3-xtx.yaml`.

Part B: `engines/radiance/patches/rad0011_plan_memory/`, `engines/radiance/patches/rad0126_nck06_nemochonk/`, and in `engines/radiance/components/serving/`: `v2/p1_producer.cpp`, `v2/p1_measurement.*`, `v2/s8_rules.*`, `contract/serving.toml`, with their tests.

## Validation

### Part A

Without cards, as tables on the pure function. The numbers are the tests' input, never the engine's:

- Recorded facts of `nemochonk-tp3-xtx`, no size stated: 1,241,756 tokens, all experts on all three ranks. The same with a host pool of 8,192, 18,336 and 0 MiB.
- The same for two other splits of this layout, 188/188/136 and 214/214/84: 1,688,943 and 2,173,420 tokens ([NCK23](../../completed/run-nemochonk-tp3/NCK23.md)).
- Equal ranks: the pools of today's rad0144 tests, unchanged. One rank: the same.
- One rank too small for all its experts and the least cache: no lending on any rank, one session.
- `kv-first`: the pools of the engine without the rule, on equal and unequal ranks.
- A stated size, 1,048,576 and 1,245,184: today's pools under both values of the setting.
- The setting: unknown value refused; a stored plan of the other value not used; the log line with a stated size and with a dense model.

Card starts of `nemochonk-tp3-xtx`, one build:

- **No size stated.** All 5,336 experts of the R9700 on its card, no promotions, about 1,241,756 tokens, the same count in both measuring rounds and in the live start. Start again from the stored plan: same split.
- **As shipped today**, for comparison. Known answers, a cold 32K prompt, 1, 4 and 8 clients: level.
- **`kv-first`**, one short start: about 1,989,789 tokens, as on 2130.4.0.
- One start of an expert layout with equal ranks and no stated size: same split as on main.

### Part B


Check old records, partial field pairs, invalid byte ranges, overflow, ordered PCI addresses, helper layouts and equal splits. Missing data retains today's calculation. Use the measured 10.3 GiB common allocation and 16.61 GiB floor. A complete matching receipt permits zero including a positive authored pool becoming zero. Check host-only tables are added once. Test explicit and implied token budgets at the boundary and one page short.

Inject a short rank separately at seal and at live startup, on fresh and stored plans. Also inject a missing proof and stale first-round proof. Each must produce one new measurement with the larger pool, one warning naming the card and bytes or tokens, and a successful start. Assert no return to zero, no reuse of the invalid receipt and no weight load on the failed live attempt. A second failure stops.

Repeat through bc-serve with the explicit budget and without it on the same pin. Record both measurement rounds, final pools, actual slot counts, pinned host memory, cold and returning 32K, greedy outputs, decode at 1/4/8, near-limit retrieval and an image request. Stop on a remeasurement loop, a short pool, any unexpected transfer, quality mismatch or repeatable decode loss.

The combined #3680 calibration with the #3710 budget and four-piece pin on build 1091e756 used a 15,608 MiB RAM tier, 526 checkpoint slots (15.51 GiB) and 95.92 GiB pinned by the process. The host pool was 21.52 GiB per rank including tables. The potential saving is 55,008 MiB (53.72 GiB), before reallocating any freed memory. Record the same counters after the fix.

## Effort & Risk

Medium. The risk is a pool that is too small: an expert that does not fit then has no place and the start fails or stalls. All-resident is therefore taken only from the final pools, never from an estimate.

## Standards



## Acceptance Criteria

- Part A: with no stated cache every expert model loads all experts that fit and the cache takes the rest, whatever the host pool; `kv-first` gives the old behaviour. A stated cache behaves as before. One rule for equal and unequal ranks, with no token count, pool size or model name in it.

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

2026-12-27: part A done on the cards, [record](../../../evidence/2026-12-27-nck27/README.md). Part B is open.

Open point for part B: on 164/164/184 the start report prints `prefill staging 1.15 GiB` although no ring exists. Fix that line with part B.

## Change Log

- 2026-12-23T20:18:45.761730+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T10:06:58.731443+00:00 (updated-by): Updated: section:notes
- 2026-12-24T10:22:46.661792+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-12-24T10:23:12.777766+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-24T10:26:19.138106+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-24T10:47:50.529177+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-24T10:51:15.149755+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:acceptance_criteria
- 2026-12-25T10:19:12.775069+00:00 (updated-by): Updated: section:notes
