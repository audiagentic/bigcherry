---
id: RSC53
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T22:59:13.643606+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# The largest cache that costs no speed, for each production model

## Description

Owner, 2026-12-24: maximum cache means the largest cache that costs no speed. This item finds it for each production model and then removes what stops it from being larger.

**NemoChonk shows the pattern.** A split with more experts on the two XTX almost doubles the shared cache, but was slower.

| Experts a layer, XTX/XTX/R9700 | Shared cache, tokens | Step, 1 client | Step, 8 clients | Free on each XTX |
|---|---:|---:|---:|---:|
| 164/164/184, shipped | 1,243,872 | 11.25 ms | 21.07 ms | 5,798 MiB |
| 222/222/68 | 2,324,592 | 11.86 ms | 23.29 ms | 436 MiB |

**Likely cause, from recorded routes.** Each XTX gets 25 to 29% more expert work, because experts are assigned by number and not by use. With the most used experts on the R9700, the same split would give the slowest card about the work it has today: 1 to 7% less in decode, 2% more in prefill ([estimate](../../../evidence/2026-12-24-nck-cache-split/README.md)). So the larger cache may cost nothing.

**Where each model stands**

| Model | Cache today | What limits it | First test |
|---|---|---|---|
| NemoChonk, three cards | 1,243,872, BF16 | Expert work on the XTX | Assignment by use, then 16/8 |
| Flash-Next, four cards | 1,048,576 at 8/8 | Experts that leave the engine cards for the cache | Step time against cache size |
| Qwen4 IQ8R, two XTX | 1,048,688 at 8/8 with no loss: 10.76 ms against 10.78 at 751,316 | Not found yet | Larger sizes, then 16/8 |
| Glimmer | 1,567,472 on two cards at 16/8; 3,695,424 on three at 8/8 | Memory only, no experts | None for the size: any one session already reaches the model's maximum |
| 27B, three cards | 930,752 at 16/8 | Memory only, no experts | List what else uses the memory of the fullest card |

## Steps

Design and review: bigcherry-3. Owners are proposals.

1. **NemoChonk: assignment by use at 222/222/68.** codex-nck13, which ran the capacity test. Container copy reordered as in NCK22's test H. Trace first, then the speed comparison. M.
2. **NemoChonk: size with 16/8.** bigcherry-4, after NCK25. A 16/8 token takes 784 bytes where BF16 takes 1,024, so the same memory holds 31% more. S.
3. **NemoChonk: assignment at load.** codex-nck13, only if step 1 passes. The engine orders the experts from a heat file, so no reordered container is needed. M.
4. **Qwen4 and Flash-Next: step time against cache size.** bigcherry-4, with the 16/8 layouts of RSC50. S a model.
5. **27B: memory list.** bigcherry-2. One start, no speed run. S.
6. **Set the sizes.** The measured size goes into each layout with its evidence. Production layouts change on the owner's order.

**First, on the owner's order of 26 December (before steps 1 to 6): all experts are loaded, then the cache takes the rest.** Design: "Experts first" below.

7. [ ] Engine: derive the cache size from what the experts leave (patch, host tests). M.
8. [ ] bc-serve: no expert pool in host memory when all experts are on the cards; no reservation round when the cache was derived. S.
9. [ ] Card run of the layouts in the table, with the literal and without.
10. [ ] Remove `kv-cache-tokens` from all 16 layouts, in the same PR as the proof of step 9.

## Detailed Solution & Technical Design

### What "costs no speed" means

Compare with the smallest cache that keeps the model's normal placement, same build and settings, order A B B A. A size is free when none of these is slower beyond the spread of repeats:

- decode step time and tokens a second at 1, 2, 4 and 8 clients;
- a cold 32K prompt;
- time to first token for a returning conversation.

The largest free size is found by halving the interval between a free and a slow size, down to 5% of the cache. It is measured for each model and is not a constant in the engine.

A larger cache helps only when conversations need it. Report also how many of today's conversations it holds.

### NemoChonk, step 1

The R9700 holds the cache. To give it more, experts must leave it, and the XTX cards must take them without becoming the slowest card. An expert that is rarely used costs memory but little time. So the XTX get many rarely used experts, and the R9700 keeps the few that are used most.

1. Fit each layer's assignment for 222/222/68 from recorded routes, with the measured cost of an expert call on each card. NCK22's joint_map.py does this.
2. Record new routes from other material: code, prose, long documents and other languages. Score the assignment on them. **Stop** if the slowest card has over 3% more expert work than the shipped layout.
3. Reorder a copy of the container: both expert projections with their scales, router rows and bias, together.
4. Trace one start. The slowest card's expert time must match the estimate. If it does and the step is still slower, the cause is elsewhere: compare waits, scratch memory and the 436 MiB left free.
5. Speed comparison of three arms: shipped, 222/222/68 by number, 222/222/68 by use.
6. Quality against the native weights with NCK25's paired test, since a reordering can change routing near ties.

If 222 is not free, try 210 and 196 a layer. The estimate gives them less work on the XTX.

Faster XTX expert kernels help too. With them, the extra experts cost less time. NCK24 and NCK26 have the prefill kernels, and a test after they merge may allow a larger size. Repeat step 5 then, and not before.

### NemoChonk, step 3

The engine already splits experts by count. It gains an optional order: a heat file, named by the layout, from which it assigns the counts by use when loading. The file is measured by the usual heat recording. The router rows are reordered at the same time, so results are the same as with the reordered container. No order file: today's behaviour.

### Qwen4 and Flash-Next, step 4

Here a larger cache pushes experts to a helper or to host memory. On Qwen4 IQ8R, 3.77 GiB a card moved to host memory and the step time did not change. So the free size is larger than 1,048,688 tokens at 8/8, and 16/8 may fit as well.

For each model, run four sizes at 8/8 and at 16/8. Read the experts fetched from host memory in each step beside the step time. The free size ends where fetched experts appear in the step time.

If 16/8 is free only at a smaller size than 8/8, give both figures to the owner.

### 27B, step 5

The model is dense, so nothing but memory limits the cache. List each card's memory after a start: weights, cache, work buffers, free. The cache is split between the cards, and the fullest card sets the total. Look for memory on that card that can move to another card or to the host without being read in every step. Decide on more work from the list.

### Experts first (owner, 26 December 2026)

Owner: the cache is measured after all experts are loaded. The cache is what remains, no layout states `kv-cache-tokens`, one session may use the smaller of the model's maximum and the cache, and there are 8 sessions.

**The engine does not do this today.** On a MoE layout it does the opposite, with a literal or without:

- `vram_budget_resolve` has two rules. Where the cache can lend its idle blocks (every `expert_tiered` layout), the experts get only what the host pool cannot hold, and the cache gets the rest. Only a cache that cannot lend uses experts first.
- The missing experts then live in memory lent by the cache. As conversations fill the cache, it takes that memory back, and those experts are read over PCIe. The literal only limits how much is taken. It does not stop it.
- On qwen4-tp2-xtx-iq8r with 1,048,576 tokens, each card owns 3,877 slots for 5,120 experts. About a quarter depend on lent memory.
- Even where all experts fit with room to spare (flashnext-4gpu), the pool is sized without the 32 slots the mover keeps free. So 32 experts stay in host memory while the card has free room.

The prefetch at slow starts (RSC61) and the take-backs under load (RSC60) act on experts that are off the card. Where all experts are on the card, neither can happen.

**Expected sizes, from the memory reports of recent starts.** Estimates; step 9 measures them.

| Layout | Cache now, tokens | Experts now | Cache with all experts loaded | One session |
|---|---:|---|---:|---:|
| flashnext-4gpu, 8/8 | 524,288 | all but 32 on the cards, room unused | about 860,000 | 524,288 (yarn:2) |
| nemochonk-tp3-xtx | 1,243,872 | all on the cards | 1,243,872 | model maximum, or the cache |
| qwen4-tp2-xtx-iq8r, 8/8 | 1,048,576 | about 75 % owned, the rest lent | **about 435,000** | **about 435,000** |
| qwen4-r9700-iq4r (test), 8/8 | 1,048,576 | about 87 % owned, the rest lent | about 880,000 | about 880,000 |
| flashnext-r9700 (test) | 524,288 | 26 % | does not fit, see below | 524,288 |
| Glimmer, 27B | no experts | - | unchanged | unchanged |

Qwen4 on two XTX loses more than half of its longest session. This follows from the order and is reported to the owner with the measurement.

**Rule.** One number T, the cache in tokens, is derived before the VRAM split and then used exactly as a stated `kv-cache-tokens` is used now. The rest of the path stays: floor, ceiling, `cap_pools`, session limit, refusal.

- For each rank: room = its claimable VRAM - static weights - all its experts - the mover's spare slots, in whole MiB. T = the least number of tokens any rank pages in its room, down to a whole block.
- T is never more than sessions x the wanted length. Memory above that stays free, as today.
- **All experts fit** when every rank's room holds its fixed state and one batch for each session (`max-num-seqs` x `max-num-batched-tokens`), or one session of `max-model-len` where the config states it. The numbers come from the config; there is no new constant.
- **They do not fit** (flashnext-r9700 and the other Flash-Next layouts without enough helpers): T = one session of the wanted length, YaRN included, and the experts get everything else. This equals the literal in those layouts, so nothing changes for them. The start log says how many experts stay in host memory and why.
- A stated `kv-cache-tokens` still wins. It stays an option for users; our layouts do not use it.
- No model or layout name decides anything.

**Uneven ranks.** The common split cannot hold NemoChonk's largest expert part beside its largest static part. Today `nano_resident` (rad0126) then gives each rank its own pools, but only for one architecture name. Its condition becomes: experts first applies, and the ranks differ. T comes from the same per-rank formula, so its result for NemoChonk must not change.

**With helpers.** The helpers are filled first, as now; the engine card holds the rest, and the cache is what remains there. The later round that reserves more experts for the engine card (RUM36) must not run when T was derived: the cache already has that room. If the helpers can hold every expert and the cache reaches its ceiling, there is room left and the round runs as today.

**Host memory.** With every expert on the cards, bc-serve needs no expert pool. The rule exists (0 when the resident bytes reach the total) and failed only because the split was made cache first, and for uneven ranks because the report is written before their split (NCK27, first change). Qwen4 on two XTX then frees about 35 GiB and NemoChonk about 54 GiB for the RAM cache. The live start must not depend on a few MiB of free VRAM: experts keep their place, and T gives way. A live T below the sealed one by more than the drift margin is a room refusal and measures again.

**What this changes in other items**

- RSC60 and RSC61: the loss with the RAM cache on qwen4-r9700-iq4r comes from experts off the card. Measure that layout again after step 7, before more work on it. Flash-Next on one R9700 still needs both fixes.
- RSC48: its long-context work for Qwen4 matters less at 435,000 tokens. Decide after step 9.
- RSC59: the RAM cache follows the card cache (1.5 times), so it changes size too. RSC51's stored terms are keyed by configuration and are measured again.

**Second version (26 December, after codex's NO-GO on the first).** The first version treated the derived number like a stated one everywhere. That is wrong in four places; where the text above differs, this holds.

1. **Order.** The stated amount is applied inside the rank loop, before `kv_floor` is taken from it. The derivation comes later, so `kv_floor` is computed again. Otherwise the plan is refitted with a full session as its floor and the experts lose their place again.
2. **Stable and live values.** The live check compares `kv_one_session` and `vram.kv_ceiling` exactly. A number that follows free VRAM would refuse a good start after a change of a few MiB. The plan keeps two stable values, from configuration and program only, and holds the mode and T in fields of their own.
3. **Live start.** T is the smaller of the sealed and the feasible one, for all ranks together. It never grows, since the RAM cache and checkpoints were sized for the sealed T. Below the sealed T by more than the drift margin, or in the other mode, the start is a room refusal and is measured again. It never changes to one full session silently.
4. **Uneven ranks.** `bc_plan_memory_note` can end the start before the ranks get their own pools. For uneven ranks in this mode, the decision moves behind the final split, where the resident experts and the host demand are written as well (NCK27).

The check of a stated `kv-cache-tokens` against `max-model-len` stays where it is and applies to stated values only. A stated `max-model-len` enters the derivation as the least the cache must hold.

**Third version (26 December, parts 2 and 3 of codex's review).** Where it differs, this holds.

- **`vram_budget_resolve` is not changed.** The derived pools are the final ones for even and uneven ranks. All experts and the spare slots are counted once for each rank, from the same function the mover uses. The largest rank sets the published value. Maxima of different ranks are not added.
- **Units.** `paged_tokens` takes bytes and `pool_mib_for_tokens` takes and returns MiB, with -1 for no. The least is checked after T is rounded to blocks.
- **NemoChonk: no number is promised before parity is shown.** The recorded start of 24 December gives 1,241,756 tokens (weights 16,998 / 16,998 / 18,385 MiB, cache 181 / 181 / 12,393 MiB). The derivation therefore uses rad0126's terms, which charge every rank the largest queue memory of all. Charging each rank its own would give the R9700 80 MiB more, about 8,000 tokens; that is a later change, not part of this one. Until the parity test passes, the architecture test in rad0126 and the literal in `nemochonk-tp3-xtx` both stay.
- **What removing only the literal does** is on record from the same day: the R9700 kept 1,756 MiB of weights, and 16.23 GiB of experts a rank were read from host memory.
- **Reserving more experts on the engine card** is allowed only when the helpers hold every expert, the cache has reached the full demand (sessions x wanted length), and the card still has free room. It never runs in the one-session case. The comparison uses the preserved demand, since the ceiling has become T.
- **When only a session shorter than the model's maximum fits** beside all experts, that is the session limit. This is the owner's rule and needs no further decision; the start log and `bc-serve explain` name the limit and its reason. Only below the least, where 8 sessions could not each hold one batch, does the one-session case apply. No layout we have lies between the least and 435,000 tokens.

**Fourth version (26 December), the last points of codex's review.**

- The room needs the common claimable VRAM, which `vram_budget_resolve` computes. A trial run of the same function gives it. It does not depend on how experts and cache share the rest.
- NemoChonk's formula in rad0126 takes the larger of the rounded common pools and the claimable room. The two can differ by the rounding of one MiB. If the parity test shows that MiB, it is added to the formula and not to the test.
- A drafter whose experts are forced into host memory keeps that place and its host allocation. "All experts" then means the trunk's.
- **The least is a policy, not a limit of the scheduler.** Sessions x batch only says when a cache is too small to be of use. Above it the owner's order holds: residency comes before a longer session. A layout that needs a longer one states `max-model-len`.

**NemoChonk's parity number.** rad0126 logs 1,241,756 tokens before rounding to blocks. The derivation rounds down to a whole block of 16 tokens, so its T is **1,241,744**. Parity means the six pool sizes are identical and T is 1,241,744; 1,241,756 is the value before rounding. This holds wherever the two numbers appear in this item.

**T stays raw (26 December, final).** This replaces the rounding of T in the pseudocode and in the paragraph on NemoChonk's parity number. T is the least `paged_tokens` of all ranks, not rounded, exactly as `nano_resident` keeps it today: 1,241,756 for NemoChonk. Only the comparison with the least uses the count rounded down to whole blocks (1,241,744 there). The session limit already rounds to blocks by itself (`pool_tokens`). bigcherry-4's test on the recorded facts gives the rooms and all six pools of today.

## Code Samples & Guidance

```text
fit(layer, counts = [222, 222, 68], cost = us per call on each card):
    for expert in order of use, highest first:
        give it to the card with room whose load after it is lowest    # load = calls x cost
    swap pairs while the slowest card's time over all batches falls

free(size):
    arms = [base, size, size, base]
    for m in measures: fail if size is slower than base beyond the repeat spread

largest = halve the interval between the last free size and the first slow one
```

**Experts first**, fourth version (codex's review complete). All counts are int64; a product that overflows refuses.

```text
# pure function, tested without cards. pool_mib_for_tokens(tokens, max MiB) -> MiB, fixed state included, or -1
#                                      paged_tokens(BYTES) -> tokens, or unbounded
derive(ranks, claimable, arena_max, max_seqs, max_tok, wanted, stated_length) -> {mode, T, least, weights_mib[], kv_mib[]}:
    demand = max_seqs * wanted                                      # kept; never overwritten by T
    least  = min(max(max_seqs * max_tok, stated_length or 0), demand)
    T = demand
    for rank i:
        all[i]         = drafter experts forced to the host ? expert_vram_floor_draft_hosted(wf[i], 0)
                                                            : expert_vram_floor(wf[i], 0)      # spare slots included, once
        weights_mib[i] = ceil_mib(statics[i] + all[i])
        room_mib[i]    = floor_mib(claimable) + vram_budget_rank_spare_mib(cfg, facts, i, false)
                         + floor_mib(max(arena_max - arena[i], 0)) - weights_mib[i]            # rad0126's terms, no others
        if room_mib[i] < 1 or pool_mib_for_tokens(i, least, room_mib[i]) < 0: return one_session
                                                                     # also the check of a rank with fixed state only
        n = paged_tokens(i, room_mib[i] * MiB)
        if n != unbounded: T = min(T, n)
    T = T rounded down to a whole block of every paged group of every rank
    if T < least: return one_session                                 # after rounding
    for rank i:
        kv_mib[i] = pool_mib_for_tokens(i, T, room_mib[i]);  if kv_mib[i] < 0: return one_session
    return {experts_first, T, least, weights_mib, kv_mib}
one_session = {T = wanted}                                           # the stated path, as with today's literal

# Engine::plan, after tables and draft experts have their place, before vram_budget_resolve
if kv-cache-tokens stated, or no rank has experts, or an excluded case: as today
trial = vram_budget_trial(facts as they are)                         # only for claimable and arena_max: they do not depend
                                                                     # on how the rest is split; a refusal: as today
d = derive(ranks, trial.claimable, trial.arena, ...)
# after the mode is known, before facts are overwritten:
stable.kv_one     = max over ranks of pool bytes(d.mode == experts_first ? least : wanted)
stable.kv_ceiling = max over ranks of f.kv_ceiling
if check mode:
    if d.mode != sealed.mode or d.T < sealed.T - tokens(drift margin): refuse for room (exit 4)
    d.T = min(d.T, sealed.T);  d.kv_mib again for d.T
for rank i: facts[i].kv_one = facts[i].kv_ceiling = pool bytes(d.T)
kv_floor = max over ranks of facts[i].kv_one

vram_budget_resolve(...)                                             # unchanged
if d.mode == experts_first:                                          # even and uneven ranks alike
    vb.experts = max over ranks of all[i];  vb.stage = 0
    rank_cfg[i].weights = d.weights_mib[i];  rank_cfg[i].kv = d.kv_mib[i];  kv_planned_tokens = d.T
    no refit; no later step may take from these pools
re-split the host pool by each rank's final overflow                 # 0 here, but a host-forced drafter keeps its part
bc_plan_memory_note(stable, d.mode, d.T, final pools)
bc_plan_memory_note_ranks(final pools, resident experts of each rank)
every rank against its own claimable VRAM; refusal names rank and shortfall
configure_kv: every rank must page d.T

# bc-serve
seal {mode, T, demand}; a plan without them is measured again
reserve_round = every condition of today and (kv stated or
                (mode == experts_first and T == demand and the helpers hold every expert and the engine card has free room))
expert_pool   = 0 if every rank's final pools hold all its experts, else as today
exit 4 of a stored or a fresh plan: measure once more, as today
```

## Files

- docs/evidence/2026-12-24-nck-cache-split: the estimate
- NCK22's tools: tools/lab/radiance/nck18_mtp.py and the capacity test's scripts
- engines/radiance/patches/rad0126_nck06_nemochonk: order from a heat file (step 3)
- layouts/radiance: sizes and heat files (RSC52)

- engines/radiance/patches/rad0130_context_defaults and components/serving/context_limit.h: where a stated amount is applied; the derivation belongs beside it (new patch or the same, implementer's choice)
- engines/radiance/patches/rad0126_nck06_nemochonk: `nano_resident` loses its architecture test
- engines/radiance/patches/rad0011_plan_memory: final per-rank pools and the derived flag in the plan
- engines/radiance/components/serving: session.cpp (reservation round), v2/p1_producer.cpp, v2/s8_rules.cpp (pool), effective.h (source of the value)
- layouts/radiance: 16 files lose the literal; test layouts with fewer than 8 sessions get 8 unless their description says why

## Validation

Smallest disproving test: score the by-use assignment on routes from other material (step 1.2). It needs one recording and no new kernel. If the used experts differ too much between kinds of text, the idea ends there.

Then the trace, the speed comparison and quality, in that order. All arms report zero expert moves and nothing read from host memory during decode.

For step 3: the start with a heat file gives the same tokens and log probabilities as the reordered container.

**Experts first, without cards.** Pure function with recorded facts of real starts:

| Case | Expected |
|---|---|
| qwen4-tp2-xtx-iq8r facts | all experts and spares in the weights pool; T about 435,000; prefill staging 0 |
| the same with any host pool from 0 to the full plane | the same T: it does not depend on the host pool |
| flashnext-4gpu facts, engine card with 4,049 experts | all resident including the 32; session 524,288; T about 860,000 |
| flashnext-r9700 facts | does not fit: T = 524,288, split as with the literal |
| NemoChonk facts, three uneven ranks | 1,243,872 tokens and the pools of today; the same after the architecture test is gone |
| dense model; stated kv-cache-tokens; stated max-model-len | as today; as today; that length is held or the start says why not |
| room one MiB below and above the least | does not fit / fits |
| free VRAM 16 MiB lower at the live start | experts unchanged, T lower |

The core tests need the test build; the log must show their names.

**On cards**, literal against derived on one build. For each layout: pools and slot counts at the start; **fill the cache to over 90 % with returning conversations, then decode**: no expert promoted from host memory and no lent block in use. Then 1, 4 and 8 clients and a cold 32K prompt, with an empty cache and with a full one. Known answers near the longest session.

Pass: no loss at any client count with the empty cache, and with the full cache no slower than with the empty one beyond the spread. A smaller longest session on Qwen4 is reported, not judged here.

**Added after codex's review.** Live start against a sealed plan, even and uneven ranks:

| Free VRAM at the live start | Expected |
|---|---|
| 16 MiB more | sealed T, no growth, admitted |
| 16 MiB less on one rank | T lower on all ranks alike, experts unchanged, admitted, stable fields equal |
| less by more than the drift margin | exit 4, one new measurement, new T in the new plan |
| so little that the least no longer fits | exit 4, not one full session |
| stated kv-cache-tokens that no longer fits | refused as today, its own message |
| plan sealed before this change | measured again |

Also: `kv_floor` after the derivation equals the derived pool; the refit leaves experts and spare slots untouched; NemoChonk facts pass without an exit before the rank split; `configure_kv` pages T on every rank.

**Added after parts 2 and 3 of the review.**

| Case | Expected |
|---|---|
| recorded NemoChonk facts of 24 December | exactly 1,241,756 tokens and the six pool sizes above |
| even ranks whose static and expert maxima lie on different ranks | each rank's own sum, no added maxima; spare slots once |
| least above the full demand (one short session) | capped at the demand |
| T just above the least before rounding, below it after | one session |
| T about 860,000 against a demand of 8 x 524,288 | no reservation round |
| T equal to the demand, helpers hold everything, free room | reservation round as today |
| T equal to the demand, engine card holds experts | no reservation round |
| one-session case | no reservation round; experts may be read from host memory |

The card test "no expert promoted from host memory" applies to the experts-first mode only.

**Added with the fourth version.** A probe that answers -1; batch size above the wanted length; a rank with fixed state only, with room and without; a drafter forced to host memory; the one-session case against the literal with the same owner map gives identical pools; a layout with a stated `kv-cache-tokens` keeps today's reservation round.

NemoChonk's recorded facts: `paged_tokens` gives 1,241,756, T after rounding is 1,241,744, pools 16,998 / 16,998 / 18,385 MiB of weights and 181 / 181 / 12,393 MiB of cache.

NemoChonk, final: T is 1,241,756; whole-block coverage 1,241,744 is a separate check; six pools as recorded.

## Effort & Risk

Step 1 needs one recording, one container copy of 55 GiB and one card session. Step 3 is the only engine change.

Risks:
- The estimate covers expert work, not the whole step. An earlier by-use order at the shipped split saved 2% of prefill and nothing in decode.
- With by-use order, drafting accepted slightly fewer tokens on greedy prompts in that trial (44.4 against 46.6%). Judge tokens a second as well as step time.
- 436 MiB free on each XTX is little. Test with 8 clients, images and a prompt of maximum length.

## Standards

- Expert placement comes from measured use, never from a list of expert numbers in code
- Sizes are measured for a layout and stated there with evidence
- NemoChonk quality is judged with a step size control (NCK25)
- No loss at any client count

## Acceptance Criteria

- Each production model has a measured largest free size, with the next larger size and what it costs.
- NemoChonk: a cache above 1,243,872 tokens with no loss at 1, 2, 4 or 8 clients, or the trace that shows why not.
- The 27B has a memory list and a decision.

## Notes

2026-12-24 (AEDT): created on the owner's direction. This rule takes the place of "always the model's maximum" where the two differ. For qwen4-r9700-iq4r, the largest size measured without a loss is 688,148 tokens; 1,048,644 costs about 3% a step.

2026-12-24 (AEDT), expert helpers: a helper card is not automatically better than host memory for the experts that a larger cache pushes out. On qwen4-r9700-iq4r at 1,048,576 tokens, an RX 7900 XTX helper took 18.7 ms a step at 1 client against 10.8 to 11.0 ms with host memory, and 517 to 546 tokens a second at 8 clients against 839 to 862. Step 4 therefore starts with host memory and adds a helper only as a measured arm. The RX 6900 XT arm for IQ4R waits for KSR12.

2026-12-25. One remaining step: NemoChonk with experts assigned by use at 222/222/68, speed at 1, 4 and 8 clients against the shipped split (step 1), bigcherry-4, after the present card queue. Pass: the larger cache goes to the owner. Fail: the shipped size stays and this item closes. For Qwen4 the size is limited by the score table (RSC48); Flash-Next has the owner's 524,288 tokens; the 27B uses all free memory.

## Change Log

- 2026-12-23T22:59:13.643606+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:46.910154+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T01:46:44.335178+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.371596+00:00 (updated-by): Updated: section:notes
- 2026-12-25T18:10:24.367903+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation
- 2026-12-25T18:13:40.198848+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-25T18:14:33.067142+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-25T18:15:10.904940+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-25T18:15:30.393560+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T18:15:51.297181+00:00 (updated-by): Updated: section:detailed_solution, section:validation
