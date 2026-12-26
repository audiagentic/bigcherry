---
id: RSC53
order: 0
plan: run-serving-configuration
state: completed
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

**Owner, 26 December 2026: today's layouts stay; the work is about adding features, not about layouts.** The Qwen4 layout question is closed: `qwen4-tp2-xtx-iq8r` is unchanged.

One step is left, the feature itself:

8. [x] The engine's default when a layout states no cache size: experts first, the cache takes what is left, configuration can override ("Experts first" below). One edit, about 20 lines, with its tests; one start that shows it on a card. bigcherry-4 implements, codex and bigcherry-3 review. No shipped layout changes, since each states its size. S.

Dropped with that decision, no feature in them: the NemoChonk size studies (1, 2), step time against cache size for Qwen4 and Flash-Next (4), the 27B memory list (5), setting sizes in layouts (6, 9). Assigning NemoChonk's experts by use at load (3) is a feature the owner asked for; it moved to NCK26 step 7. Step 7 is done; its results stay below for a later question.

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

Owner: the cache is measured after all experts are loaded; one session may use the smaller of the model's maximum and the cache; 8 sessions. These are configuration settings: the default is experts first, and configuration can override it.

**Today it is the other way round.** Where the cache can lend idle memory (every `expert_tiered` layout), `vram_budget_resolve` gives the experts only what the host pool cannot hold, and the cache gets the rest. The missing experts live in lent memory and are pushed out as conversations fill the cache. On qwen4-tp2-xtx-iq8r each card owns 3,877 slots for 5,120 experts.

**What configuration gives today.** Read from the source; step 7 confirms it.

| Layout | By configuration | Expected |
|---|---|---|
| qwen4-tp2-xtx-iq8r | `kv-cache-tokens: 425984`, or no `kv-cache-tokens` and `max-model-len: 262144` | all experts resident, host pool 0; the second way gives the cache the rest, about 435,000 tokens |
| qwen4-r9700-iq4r | the same with about 860,000 | about 880,000 tokens |
| flashnext-4gpu | raise `kv-cache-tokens` towards 850,000 | experts stay resident, more cache |
| nemochonk-tp3-xtx | its literal is right; it stays | unchanged |
| flashnext-r9700 and others whose experts do not fit | the literal stays | unchanged |
| Glimmer, 27B | nothing to do | unchanged |

`host-pool-mib: 0` alone is not enough. bc-serve takes the pool as a first guess and asks whether all experts fit beside one full session. For Qwen4 a session of 1,048,576 tokens does not, so it sets a pool of 17,611 MiB, and the cache comes first again.

Removing the literal alone makes things worse until step 8 is in. NemoChonk without it read 16.23 GiB of experts a rank from host memory on 24 December.

**The default.** One edit in `Engine::plan`, before `vram_budget_resolve`, when `kv-cache-tokens` is not stated:

- All experts, their spare slots and a small least cache fit: the experts' floor becomes all of them, and the cache's minimum becomes the least. The least is 8 sessions x one batch, or a stated `max-model-len`. The code that exists does the rest: the cache gets the remainder, the session limit follows from it, and bc-serve finds that no expert pool is needed.
- They do not fit: the engine's own second rule applies. Experts first, and the cache keeps one session.
- A stated `kv-cache-tokens` works as today.
- Uneven ranks (NemoChonk) work as today and keep their literal.

No new plan fields, no change in bc-serve, no model name. The live cache may differ from the planned one by a few MiB, as on the 27B today.

**Consequences.** Qwen4 on two XTX can no longer hold one session of 1,048,576 tokens; about 435,000 is the limit. The owner has been told. The RAM cache loss on qwen4-r9700-iq4r (RSC60, RSC61) comes from experts off the card and is measured again after step 8.

An earlier, larger design (derived and sealed token count, own pools for each rank, a new reservation rule) was dropped the same day on the owner's direction. It is in the history of this file.

**Limits and guards of the default (codex's check).**

- **Readers.** `kv_one_session` in the plan becomes the cache's minimum, which can be less than a session. Checkpoints and the RAM cache do not read it. Only the start line of `bc_plan_check.cpp` names it "one full-length session"; its wording changes to "the cache's minimum".
- **Host pool.** It is 0 only without a `kv_backing_floor.fraction_ppm` calibration, which is the case on our host. With a high value bc-serve may still reserve the pool. That costs host memory; the experts keep their place, since the refit never goes below their floor.
- **A live start that crosses the limit** between fits and does not fit has another minimum than its plan. The exact comparison refuses it. A stored plan is then measured again, as today.
- **A probe that fails** (-1) counts as does not fit.
- **Everything fits, cache ceiling included:** the split gives the experts without their spare slots, and the refit raises them to the floor, spare slots included.
- **A cache that cannot lend** already uses experts first; there the edit sets floor and minimum only.

**Scope and one open measurement (codex: GO for the experiment, not yet for promotion).**

- The edit applies to starts by bc-serve and to caches that can lend, and to nothing else. Outside bc-serve no refit follows, and the spare slots would be missing.
- **flashnext-4gpu still reserves experts for the engine card.** After the first measurement bc-serve asks how many experts the engine card could hold. The report counts the 32 spare slots as room, so 4,049 experts look like 4,081. A second measurement then moves experts between cards and changes the cache a little. No rule is added for this. The card run records both measurements, the final owner map, the cache and the experts read from host memory, and compares speed with today's map. If the new map is slower, `flashnext-4gpu` keeps a stated `kv-cache-tokens`.

**Results of the config-only starts (26 December, release 2130.1.0; pools only, no speed yet).** They correct the table "What configuration gives today".

| Layout, setting | All experts on the cards | Cache, tokens | Longest session | Work memory a card |
|---|---|---:|---:|---:|
| Qwen4, two XTX, today (cache 1,048,576) | no, 3,854 of 5,120 | 1,048,688 | 1,048,576 | 2.64 GiB |
| no cache size, `max-model-len` 262,144 | yes | 701,752 | 262,144 | 0.95 GiB |
| no cache size, `max-model-len` 425,984 | yes | 635,224 | 425,984 | 1.30 GiB |
| no cache size, `max-model-len` 598,016 | **no, 0 owned** | - | 598,016 | 1.67 GiB |
| `kv-cache-tokens` 425,984 | no, 5,041 of 5,120 | 426,048 | 425,984 | 2.64 GiB |
| flashnext-4gpu, today (524,288) | all but 32 | 524,288 | 524,288 | 1.85 GiB |
| flashnext-4gpu, `kv-cache-tokens` 851,968 | **no**, 4,350 on the engine card | 852,004 | 524,288 | 1.85 GiB |

- **The length decides the work memory.** On Qwen4 the engine's work buffers grow with the longest session, because of the score table (RSC48). A shorter stated length gives that memory to the cache. The estimate of 435,000 tokens left this out.
- **For Qwen4, `max-model-len` is the right setting, not `kv-cache-tokens`.** The three points lie on a line: cache = 808,000 - 0.406 x length. Cache and length meet at about 574,000. **`max-model-len: 557056` is the proposal:** about 580,000 tokens of cache, all experts resident, and some 25,000 tokens of margin.
- **Above that point it breaks at once.** At 598,016 one session no longer fits beside the experts. bc-serve then keeps the host pool and the cards own no expert. The default of step 8 prevents this.
- **With the default alone** Qwen4 would get about 380,000 tokens, since the work buffers stay sized for 1,048,576. So the layout states its length even after step 8.
- **RSC48 is worth more than stated before.** With its smaller score table the work memory no longer grows with the length, and Qwen4 could have up to about 800,000 tokens with all experts resident.
- **flashnext-4gpu:** the engine card also holds the draft head's experts, 5,687 units and not 4,049. The room beside them is about 10.4 GiB, or 610,000 to 630,000 tokens. The layout keeps 524,288 until the default is measured there.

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

**Experts first**, the whole change:

```text
# Engine::plan, after tables and draft experts have their place, before vram_budget_resolve
if kv-cache-tokens not stated and placement == expert_tiered and experts exist
   and no fleet claim and the ranks hold equal expert bytes:
    if vram_budget_trial(cfg, facts, &trial) is ok:
        all   = max over ranks of the all-resident floor: expert_vram_floor(wf, 0)      # spare slots included
                (expert_vram_floor_draft_hosted when the drafter's experts are forced to the host)
        least = max over ranks of pool bytes(min(max(max_seqs * max_tok, stated max-model-len), max_seqs * length))
        if all + least + 2 MiB <= trial.elastic:         # 2 MiB: weights and cache round separately
            for each rank: facts.expert_floor = all;  facts.kv_one = least
        else:
            for each rank: facts.lends = false           # experts first, the cache keeps one session
        kv_floor = max over ranks of facts.kv_one        # was taken in the rank loop
```

## Files

- docs/evidence/2026-12-24-nck-cache-split: the estimate
- NCK22's tools: tools/lab/radiance/nck18_mtp.py and the capacity test's scripts
- engines/radiance/patches/rad0126_nck06_nemochonk: order from a heat file (step 3)
- layouts/radiance: sizes and heat files (RSC52)

- a new patch on core/engine_bringup.cpp (rad0144), with its test
- layouts/radiance: the literal leaves the Qwen4 layouts and flashnext-4gpu with step 9; the others keep it

## Validation

Smallest disproving test: score the by-use assignment on routes from other material (step 1.2). It needs one recording and no new kernel. If the used experts differ too much between kinds of text, the idea ends there.

Then the trace, the speed comparison and quality, in that order. All arms report zero expert moves and nothing read from host memory during decode.

For step 3: the start with a heat file gives the same tokens and log probabilities as the reordered container.

**Experts first.**

Without cards, on recorded facts: Qwen4 on two XTX (all resident, about 435,000 tokens, the same for every host pool); Qwen4 on one R9700; flashnext-4gpu; a case that does not fit; room one MiB below and above the limit; stated `kv-cache-tokens`, a dense model and uneven ranks give exactly today's split.

On cards, step 7 and again step 9: slot counts and pools at the start; then the cache filled to over 90 % with returning conversations while decoding, with no expert read from host memory; 1, 4 and 8 clients and a cold 32K prompt against the layout of today; known answers near the longest session. For flashnext-4gpu also the owner map: the same 9,723 / 9,723 / 1,583, or the difference named and measured.

Pass: no loss at any client count. A smaller longest session on Qwen4 is reported, not judged here.

Added after codex's check: calibration 0 and a high value (experts resident in both; pool 0 only in the first); failed probe; cache that cannot lend; both ceilings fit (spare slots resident); a stored plan made on the other side of the limit is measured again.

flashnext-4gpu: both measuring rounds, final owner counts, no expert read from host memory with a full cache, and speed against today's owner map.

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

- A layout that states no cache size starts with all experts on the cards where they fit, and the cache takes the rest; where they do not fit, the engine's own rule applies.
- A stated `kv-cache-tokens`, a dense model and uneven ranks give exactly today's split, shown without a card.
- One start on a card with the default: experts and cache as planned, a correct answer, no fault.
- No production layout changes.

## Notes

2026-12-24 (AEDT): created on the owner's direction. This rule takes the place of "always the model's maximum" where the two differ. For qwen4-r9700-iq4r, the largest size measured without a loss is 688,148 tokens; 1,048,644 costs about 3% a step.

2026-12-24 (AEDT), expert helpers: a helper card is not automatically better than host memory for the experts that a larger cache pushes out. On qwen4-r9700-iq4r at 1,048,576 tokens, an RX 7900 XTX helper took 18.7 ms a step at 1 client against 10.8 to 11.0 ms with host memory, and 517 to 546 tokens a second at 8 clients against 839 to 862. Step 4 therefore starts with host memory and adds a helper only as a measured arm. The RX 6900 XT arm for IQ4R waits for KSR12.

2026-12-25. One remaining step: NemoChonk with experts assigned by use at 222/222/68, speed at 1, 4 and 8 clients against the shipped split (step 1), bigcherry-4, after the present card queue. Pass: the larger cache goes to the owner. Fail: the shipped size stays and this item closes. For Qwen4 the size is limited by the score table (RSC48); Flash-Next has the owner's 524,288 tokens; the 27B uses all free memory.

2026-12-26, Qwen4 on two XTX: experts first wins (bigcherry-4, A B B A, release 2130.1.0). A is today's layout. B has no `kv-cache-tokens` and `max-model-len: 524288`: 595,448 tokens of cache, all 5,120 experts resident on each card. Means of two starts:

| Cache | Clients | A | B |
|---|---|---:|---:|
| empty | 1 / 4 / 8, ms a step | 10.40 / 14.66 / 22.23 | 10.42 / 14.52 / 22.05 |
| full | 1, tokens/s | 209 | 212 |
| full | 4, tokens/s | 407 | 532 (+31 %) |
| full | 8, tokens/s | 596 | 698 (+17 %) |
| full | cold 32K, first token | 13.98 s | 9.78 s |
| all | experts copied from host memory in a start | about 1,004 GiB | 0 |

- **The cache was full.** The engine keeps a quarter of the pool free for new work (`trim_prefix_cache`, reserve = total / 4), so 0.75 is the most idle conversations can fill. All four starts read 0.750 after the fill. The "over 90 %" in this item cannot be reached with idle conversations and is replaced by "filled until the gauge stands at 0.75".
- Tokens per second at 4 clients with an empty cache spread from 520 to 558. The step times show no loss, so the spread comes from drafting.
- **557,056 did not keep the experts resident**, against the line fitted above. The first measurement also charges two prompt buffers and the spare slots. With today's bc-serve 524,288 is the largest length tested that works. The default of step 8 is meant to allow more.
- **Not tested yet:** a known answer near 524,288 tokens; conversations that return after leaving the card, since B holds fewer on the card and more in RAM.
- This follows the owner's order of 26 December (one session = the smaller of the model's maximum and the cache) and replaces the decision of 23 December in RSC48, that a session is never shortened to keep experts on the cards.

2026-12-26, correction to the Qwen4 run above: **both arms ran with the RAM cache off** (`host-kv-mib: 0`). They came from an older private copy of the layout, while the production layout has `host-kv-mib: auto`. So A is not exactly today's production layout. The comparison of the two memory splits holds, since both arms are alike in this. Before the layout changes, A and B are repeated from the production file with the RAM cache on: full cache, 1, 4 and 8 clients, cold 32K, and the returning conversations.

2026-12-26, the repeat from the production file with the RAM cache on (bigcherry-4, A B B A, release 2130.1.0). **The speed gain is gone.** It belonged to the RAM cache being off, a setting no production layout has.

| | A, production | B, all experts first, `max-model-len` 524,288 |
|---|---:|---:|
| Cache on the cards, tokens | 1,048,688 | 591,472 |
| RAM cache | 16.99 GiB | 9.58 GiB |
| Longest session | 1,048,576 | 524,288 |
| After the fill, 1 / 4 / 8 clients, tokens/s | 211 / 518 / 713 | 211 / 520 / 706 |
| After the fill, cold 32K | 9.96 s | 9.85 s |
| 12 conversations of 60,000 tokens asked again | all found whole, 0.10 to 0.21 s | all found whole, 0.10 to 0.15 s |
| Experts copied from host memory in a start | 275 and 166 GiB | 0 |

- **Reason.** With the RAM cache on, a finished conversation is copied to RAM at once and its place on the card is given up when the experts need it. A's gauge stood at 0.03 after the fill, B's at 0.75. Idle conversations therefore cost today's layout no experts.
- **Not measured: running sessions.** They hold their cache, and A cannot give that place to experts. Replies should lose little up to about 500,000 held tokens, because the work buffer is lent as well. Prompts can lose: 34,814 tokens took 8.99 s instead of 6.27 s with two thirds of the cache held (RSC48).
- **One run decides:** seven running sessions of about 65,000 tokens each with long replies, then one cold 32K prompt; step time of the seven before and during the prompt, first token of the eighth; A B B A, RAM cache on. Both layouts hold this amount.
- **Proposal until then:** the production layout stays as it is. Its stated `kv-cache-tokens` is the configuration that overrides the default. The default of step 8 is for layouts that state nothing. B's smaller RAM cache comes from the 1.5 times rule and not from a lack of memory.

2026-12-26, running sessions (bigcherry-4, A B B A, release 2130.1.0, production file, RAM cache on). **Experts first wins here.** Reviewed: the arms differ only in the two keys and the port, all four starts have the RAM cache on, the prompts are the same (487,816 tokens in the two starts checked), no preemption, no fault. Seven sessions of 65,017 tokens reply, then a cold 32K prompt arrives.

| | A, production | B, all experts first, 524,288 |
|---|---:|---:|
| Step, seven replying | 25.81 ms | 25.43 ms |
| Cold 32K prompt, first token | 10.72 s | 8.62 s |
| Decode step while it is read | 28.3 and 29.9 ms | 26.0 and 26.3 ms |
| Until all seven reply | 111 s | 98 s |
| Experts copied to the cards in a start | 488 GiB | 0 |

- **The gauge misleads for A.** It shows the fullest pool. That is the drafter's small window pool, 129 of 1,168 blocks a session, so 7 sessions read 0.775. The shared cache itself was about 45 % full in A and 80 % in B.
- **Two cases are now known.** Idle conversations: equal. Running ones: B reads prompts faster, and replies are 1.5 % faster.
- **Not measured, and the case against B: running sessions above 591,472 tokens together,** for example eight of 100,000. A holds them on the cards. B must preempt or queue some.
- **Before the layout changes:** known answers at about 500,000 tokens in B, and eight running sessions of 100,000 tokens, one start for each arm: all finish, preemptions, total time, step time.
- This replaces the proposal above to keep the production layout. The choice is the owner's: faster prompts under load, against a longest session of 1,048,576 instead of 524,288 and room for 1,048,688 instead of 591,472 running tokens.

2026-12-26, the last two checks (bigcherry-4) and a finding about first tokens.

- **Known answers, B:** one prompt of 497,944 tokens, five of five keys, counting exact, no expert copied, no fault. Passed.
- **Eight prompts of 100,580 tokens at once, 1,000 reply tokens each, one start for each arm:**

| | A, production | B, all experts first |
|---|---:|---:|
| Last one done | 199.6 s | 177.6 s |
| First token, mean / earliest | 115 / 38 s | 147 / 126 s |
| Preemptions | 0 | 3, resumed from RAM |

- **B's first tokens are later when several long prompts arrive together, below its capacity too.** From the engine logs of the run with seven prompts of 65,000 tokens: mean 66.0 and 65.9 s in A, 80.4 and 80.7 s in B. "Until all seven reply" (98 against 111 s) hid this.
- **Cause, from the code and the start logs: the scheduler, not the memory split.** `--busy-prefill-chunk auto` keeps a prompt's chunk at or above the step the prompt stager needs: 1,024 tokens in A. With no stager the least chunk is 64 tokens in B. A therefore reads about two prompts at a time, B all of them, and in B all finish late.
- **Test by configuration, no code:** `prefill-governor: "kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000"`, as in the production layout of the 27B. The step goes to the prompt nearest its first token, and a long prompt starts only when it fits the free cache, which should also avoid the preemptions. One start of B with it and one of A with it, both loads (seven of 65,000 with the cold 32K, eight of 100,000).
- **B is proposed to the owner with this setting** if its mean first token is then no later than A's on both loads and its other gains stay.

2026-12-26, B with the 27B's `prefill-governor` setting (bigcherry-4, release 2130.1.0). Reviewed: the yaml files differ only in the stated keys, and the start logs of the first runs show the setting and the resident experts. **It passes, repeat included.**

| | A, production | B | B + governor |
|---|---:|---:|---:|
| 7 x 65,000: mean first token | 66.0 / 65.9 s | 80.4 / 80.7 s | 66.0 / 66.3 / 66.1 s |
| 7 replying, step | 25.8 ms | 25.4 ms | 25.5 to 25.7 ms, once 26.8 |
| Cold 32K as the eighth | 10.7 s | 8.6 s | 8.54 to 8.59 s |
| Decode step while it is read | 28.3 to 29.9 ms | 26.0 to 26.3 ms | 26.8 to 27.6 ms |
| 8 x 100,000: mean first token | 115.2 s | 147.4 s | 115.2 / 114.8 s |
| 8 x 100,000: last one done | 199.6 s | 177.6 s | about 202 s |
| 8 x 100,000: preemptions | 0 | 3 | 0 |

- The setting changes nothing for A (65.7 and 115.7 s, last one done 201.7 s).
- **Left of the gain:** a cold prompt under load starts about 2 s sooner, and no expert is copied from the host. The rest is equal to today's layout.
- **Proposal to the owner:** for qwen4-tp2-xtx-iq8r remove `kv-cache-tokens`, add `max-model-len: 524288` and this `prefill-governor`. It follows the order "experts first". The price is the longest session, 524,288 instead of 1,048,576, and the cache on the cards, 591,472 instead of 1,048,688 tokens. If sessions above 524,288 are needed, the layout stays as it is.
- For step 8 (the default for layouts that state nothing): with all experts resident the least chunk is 64 tokens, so such a layout needs this setting too when several long prompts arrive together.

2026-12-26, scope cut on the owner's decision (Steps). The proposals above to change a layout are closed: no.

2026-12-26, step 8 on cards (rad0144, three starts, no cache size stated, one known answer right in each, no fault): `qwen4-tp2-xtx-iq8r` all 5,120 experts a card resident, nothing lent, 371,992 tokens; `flashnext-r9700`, where they do not fit, 18.77 GiB of experts beside one session of 262,144 tokens; `flashnext-4gpu-no-tail` with helpers 19.22 GiB, 1.07 GiB from the host, two measuring rounds. Left: the promotion of rad0144. No shipped layout changes: each one with experts states its size, and the 27B and Glimmer have none.

2026-12-27, closed. Step 8 is done: rad0144 is merged (#3851) and promoted (#3865). It is not in release 2130.3.0, which was cut just before, and goes into the next one. No shipped layout changes.

## Change Log

- 2026-12-23T22:59:13.643606+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:46.910154+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T01:46:44.335178+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.371596+00:00 (updated-by): Updated: section:notes
- 2026-12-25T18:17:33.325766+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation
- 2026-12-25T18:20:01.433914+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T18:20:19.661623+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-25T18:33:07.722042+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-25T18:52:41.322522+00:00 (updated-by): Updated: section:notes
- 2026-12-25T18:53:26.622294+00:00 (updated-by): Updated: section:notes
- 2026-12-25T19:15:27.208547+00:00 (updated-by): Updated: section:notes
- 2026-12-25T20:21:56.780818+00:00 (updated-by): Updated: section:notes
- 2026-12-25T20:41:28.450249+00:00 (updated-by): Updated: section:notes
- 2026-12-25T21:15:23.847084+00:00 (updated-by): Updated: section:notes
- 2026-12-26T10:06:53.699574+00:00 (state-transition): State: pending → in_progress
- 2026-12-26T15:09:21.568628+00:00 (updated-by): Updated: section:notes
- 2026-12-26T15:09:28.324439+00:00 (state-transition): State: in_progress → completed
