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

## Files

- docs/evidence/2026-12-24-nck-cache-split: the estimate
- NCK22's tools: tools/lab/radiance/nck18_mtp.py and the capacity test's scripts
- engines/radiance/patches/rad0126_nck06_nemochonk: order from a heat file (step 3)
- layouts/radiance: sizes and heat files (RSC52)

## Validation

Smallest disproving test: score the by-use assignment on routes from other material (step 1.2). It needs one recording and no new kernel. If the used experts differ too much between kinds of text, the idea ends there.

Then the trace, the speed comparison and quality, in that order. All arms report zero expert moves and nothing read from host memory during decode.

For step 3: the start with a heat file gives the same tokens and log probabilities as the reordered container.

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
