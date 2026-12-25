---
id: RSC59
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T20:43:14.192463+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Turn per-model features into defaults that new models get without regression

## Description

Owner, 2026-12-25: are our features mostly model specific; if so, plan what can be made generic so that all models and new models get them without regression. Also: our enhancements should be on wherever a model can use them, and helpers belong to every mixture-of-experts model.

**Answer.** Mostly no. Of 40 features, 5 are architecture code. The rest is generic code that each layout switches on by hand, so a new model starts without it. The [feature table](../../../evidence/2026-12-25-feature-classes/README.md) shows every feature on every model, checked against start logs.

**What a new model gets today:** prefix cache, snapshots, a RAM cache of a fixed 12 GiB, prefill interleave, exact exchange, automatic draft depth.

**What it misses:** a RAM cache sized to its own cache, nearest resume, the drafter window in snapshots, `overlap`, block verification, exchange tuning. With a block drafter it also gets hybrid lookup, which slowed the three models we measured.

**The aim.** The engine asks what the model and the cards support and turns the feature on. The layout only overrides. A feature that cannot work is off with a reason, and never stops the start.

## Steps

Proposed owners; the lead assigns.

**Rule for every row of the flip table:** a flip that changes the effective behaviour of a main layout needs the owner's order as well as a passed gate. This includes the RAM cache size on Flash-Next. Until then the main layout states its present value, so the new default does not reach it.

1. [x] Feature table and classes, checked against start logs: bigcherry-3.
2. [x] Review of this design by the lead, 2026-12-25. The owner still has to see the list of defaults that would change.
3. [ ] Card trials 1 to 12 of the evidence page, in that order, with test layouts: bigcherry-4, after its present queue. Trial 1 is RSC49 row 1; agree with bigcherry-2 who runs it.
4. [ ] Start report: one line for each feature, with the reason when it is off (RSC55). No behaviour changes. S to M.
5. [ ] `feature-defaults` with no rule enabled. Proof: nothing changes for any shipped layout. M.
6. [ ] One rule for each PR, in the order of the flip table: trial, gate, the owner's order for main layouts, then the flip. S each.
7. [ ] Shared pipelining driver. NCK24 goes first if it is ready, otherwise slices 1 and 2. Then the bound for slice 3. M each.
8. [ ] `bigcherry onboard`. Try it on one present model with its layout emptied, then on the next new model. M.

Steps 3 and 4 can start now and do not depend on each other. Step 5 needs step 4.

## Detailed Solution & Technical Design

### Defaults to flip, in this order

| # | New default | Layouts whose behaviour changes | Needs first |
|---|---|---|---|
| 0 | Start report says what is on and why something is off | none | RSC55 |
| 1 | RAM cache sized `auto` in place of the fixed 12 GiB | Flash-Next layouts with helpers, which state nothing | trial 1, and a check of host memory on the largest |
| 2 | Drafter window kept in snapshots, for a block drafter with its own window on a model with linear state | three Qwen4 | trial 1 |
| 3 | Hybrid lookup off for block drafters, on for serial heads | qwen4-r9700-iq4r, qwen4-tp2-xtx-iq4r | trial 2 |
| 4 | Resume at the nearest snapshot; `exact` stays under `--deterministic` | both Glimmer, NemoChonk | trial 3, and the owner's word on reply quality |
| 5 | Block verification when the drafter supports coupling | 27B if its tree drafter allows it, Qwen4, Flash-Next | trial 6 |
| 6 | Combine with two or more helpers | flashnext-2xtx, -rdna2-head, -rdna2-tail | trial 8: its effect has never been measured |
| 7 | Learned expert order in place of a heat file | Flash-Next | trial 9 |
| 8 | `overlap` as the only cache method | all with a RAM cache except three 27B layouts | trial 10; RSC44 owns it |
| 9 | Early publication | all but three | trial 11; it may stay off |

Five layouts state `host-kv-mib: 0`. A default does not reach them. They need a layout change on the owner's order, after trial 1.

**Not to flip**, because the best value differs between models: 16/8 (memory decides), interleave share, governor, adaptive window, splits, and using a helper card at all.

A value stated in a layout always wins. After a flip, layouts drop the lines equal to the default in a separate change that must leave the start report the same.

### One place decides

The engine has the parts: `cfg.given` tells stated from unstated, `RadArchProbe` carries what the model code can do, and `decide(option, value, reason)` feeds the start report. The new component `feature-defaults` is called twice:

- before the model is declared, for rules that need only container, cards and probe;
- after it and before memory is planned, for rules that need the drafter, the state groups or the chosen kernels.

It lives in the engine, so a plain `radiance` start gets the same defaults. bc-serve reads the result from `/diagnostics`. Two rules stay in bc-serve, because it owns the decision: the RAM cache size (1) and the helper rules (6 and 7). They use the same table format and report line.

Each rule is one table entry: option, needed capability, value, reason when absent. A test refuses a rule that reads a model, container or layout name.

| Fact | From |
|---|---|
| engine cards, peer access, card types | device facts |
| linear state, sliding window, paged groups | declared KV groups |
| drafter type (serial, block, tree), depth, own window | declared drafter |
| coupling possible | new probe field: coupling is chosen before the model is declared |
| step can run in pieces, or why not | new probe field; Qwen4's code already works out the reason |
| 16/8 possible | `kv_layout_ok`, then kernel lookup at the split head counts |
| uneven split possible | `tp_owned_ok`, as today |
| a GPU kernel serves this operation | registry lookup that ignores CPU kernels |

**Off, never refused**

| Case | Result |
|---|---|
| Default, capability missing | Off, reason in the report |
| Stated, capability missing, output unaffected | Off with a WARNING. Today NemoChonk accepts `pipelined-prefill` and ignores it |
| Stated cache format not served | The next served format that takes no more memory, with a WARNING. If none, refuse |
| No GPU kernel for an operation the model must run | Refuse, naming operation, shape and card. A CPU kernel there would look like a hang |
| Contradicting settings | Refuse, as today |

**Stored plans.** A default that changes memory (rules 1 and 2) enters the resolved settings before the plan is keyed, so an old plan is measured again once. A stored manifest replays its own recorded values.

**Exchange tuning.** Five of six layouts, for three models, carry the same text. Keep it by card types, number of cards and link, filled by measurement. The start report must show the value and whether a kernel took it; today it shows only that a variable is set.

### Prefill interleave and governor

Both are in the scheduler and work for every text model. They are not simple flips because each is a trade: running replies pause less, and new prompts wait longer.

Today the trade is set for each model with numbers such as `auto:1`, 16,384 tokens and 120 seconds. Proposal: two goals that mean the same for every model, the longest pause allowed in a running reply and the longest wait of a short prompt. The scheduler already measures its chunk and decode times, so it can derive the interleave share, and what counts as a long prompt, from them. ENG18 first decides whether the governor stays. The owner picks the two goals once. No default changes before that.

### Helpers for every mixture-of-experts model

The hand-off is in the shared expert block, not in Flash-Next's code. A layout names the helper cards, because that is a choice of hardware. The rest follows:

| Step | Rule |
|---|---|
| Can it work | the model uses the shared block, the format has a kernel on that card, experts are numbered by range, no biases, one kind of arithmetic. Otherwise helpers are off with the reason |
| Prequeue | on where the format has it and the lane qualifies (as today) |
| Combine, expert order | flip rules 6 and 7 |
| Is it useful | the report shows experts that do not fit against the memory that can be lent. RSC58: a helper cannot win while lent memory covers them |

What is missing, in order:

1. **Prequeue at eight clients.** It helped one client and cost eight on Qwen4 IQ8R. RSC56 step B and RSC57 work on it.
2. **Prequeue for experts fed with BF16 rows** (NemoChonk, DeepSeek). The hand-off sends a coded pair for the other formats, and only that is queued ahead. Build it only when a layout with such a helper is worth using.
3. **Expert lists** (DeepSeek with IQR, int8 or MXFP4 experts). Send the model's own expert number when publishing and map it back when adding. Test with made-up lists on the CPU.
4. **Live moves for any helper arrangement.** The planner accepts only head helpers followed by one tail (RHP20).
5. **RX 6900 XT.** Qwen4 IQR: measure the bounded launch of KSR12. Qwen4 IQ8R: first start. NemoChonk: its kernels wait for a faster version. DeepSeek: no kernel; deferred.
6. **Uneven split for Qwen4 and Flash-Next.** Their code does not declare it, so two XTX plus the R9700 as engine cards is refused. Large. Compare on paper with the R9700 as helper before building it.

### Pipelined prefill as a shared mechanism

**Today.** Three model files each hold their own version of one schedule: compute one half of the prompt step on lane 0 while lane 1 exchanges the other half. The engine supplies the lanes and the waits. The rule for when to use it, the cut, the checks, the table of bounds and the fallback are copied.

**The engine cannot do it alone.** It sees a list of kernel launches and cannot know which may be cut by rows. Attention reads the rows stored before it, recurrent layers carry state, and expert routing sorts the whole batch. A wrong guess gives wrong replies without an error. The model must say it.

**Proposal: the engine owns the schedule, the model describes its step as stages.**

| Part | Owner |
|---|---|
| When to use it, where to cut, the same cut on every rank | engine: the scheduler puts the cut in the batch |
| Lanes, waits, order of exchanges, fallback and its reason | shared driver in `arch/common` |
| Buffers that both lanes touch | driver, from what the stages declare |
| What runs on rows r0 to r0+n, and what kind of stage it is | model |

Four kinds of stage cover the models we have: **row** (any cut), **carry** (first piece before second: attention with its cache, recurrent state), **exchange** (lane 1), and **whole** (both pieces must arrive first, such as a routing step that cannot be cut). The serial step is the same list with one piece, so a model written as stages gets pipelining without more code and the two paths cannot drift apart.

| Slice | Work | Proof | Size |
|---|---|---|---|
| 1 | Driver, cut in the batch, probe field, warning when `on` cannot act | made-up stages: order, waits, an error on one rank | M |
| 2 | 27B and Glimmer move to it; their copies go | the same launches in the same order as before, compared without cards; then one speed run | M |
| 3 | Two-card Qwen4 and Flash-Next: the separate exchange for wide prompt steps, the fused one for replies | first the bound (RSC49 row 8). Stop if the exchange that can be hidden is under 10 % of prompt time | M |
| 4 | Qwen4 with three or more cards moves to it | as slice 2 | M |
| 5 | NemoChonk: NCK24 step 4 written as stages | residuals and routes equal, then the bound | L |
| 6 | Other models | only when served on two or more cards | S to M each |

Slices 1 and 2 give no speed; they prevent a fourth copy. If NCK24 is ready sooner, it goes first and tests the stage list.

**When it is on.** The gain is at most the smaller of exchange and compute time, less what the unfused exchange costs. The present rule, two cards or three with an uneven split, comes from the 27B. Replace it by one measurement for each model and card set, kept with the plan. Exact exchange only.

**Memory.** Buffers used by both lanes cannot be shared with others. The start report shows the cost, because on expert models it is taken from the experts.

### No-regression gate

One command for each layout and default, one build, order A B B A:

1. Start report of both arms. The only difference is the option under test.
2. Output. Same-output options: equal greedy replies, one request at a time. Others (nearest resume, block verification): compare with two runs of the old default, and check recall in a long conversation.
3. Step time and tok/s at 1, 4 and 8 clients.
4. First token for a cold 32K prompt and for a returning conversation.
5. Card and host memory, cache tokens, snapshot slots.

**Pass:** nothing is worse than the old arm by more than the spread of its two runs. A gain at one load does not pay for a loss at another. The record goes to `docs/evidence` and `feature-proofs.json`. A default flips only when every production model with the capability passes. If one fails, find the fact that separates it. If there is none, the feature stays in the layouts.

### New models

`bigcherry onboard CONTAINER --cards ...`:

1. Without cards: declare the model at the asked split. Print each feature with on, off and the reason, and each operation with its kernel.
2. List missing kernels: operation, head size, heads per cache head, width, format, card.
3. Write a layout with only the lines that differ from the defaults.
4. With cards: one start, a repeat check, then gate steps 3 and 4 against all optional features off.

### Kernels for any shape

| Family | Generate? |
|---|---|
| Attention for prompts and replies, cache store | Worth trying: head size, heads per cache head, page and format are build parameters. Each shape still needs its own register, output and time check |
| Dense and expert multiply | Mostly generic in width. A weight format needs its own code |
| Exchange | Generic in width; tuned by card set |
| Hidden-state read, recurrent layers, router | No: one model family each |

First count the shapes our models need against those that exist. Generate a family only when at least two are missing, and build only shapes that a container uses.

## Code Samples & Guidance

```text
# component feature-defaults
struct Rule { option; needs(facts) -> ok | reason; value(facts); can_turn_off; same_output; changes_memory }

before_declare = [ prefix-resume: prefix_cache and not deterministic -> nearest
                   draft-verify:  probe.coupling_ok and depth > 1    -> block ]
after_declare  = [ checkpoint-draft-window: block drafter with own window, linear_state, prefix_cache, interval > 0 -> on
                   draft-hybrid: off if block drafter else on ]        # before the first memory probe
in bc-serve    = [ host-kv-mib: paged group -> auto
                   helper.combine: helpers >= 2 -> on
                   handoff.learned-placement: helpers >= 1 -> on ]

for r in rules:
    ok, reason = r.needs(facts)
    if cfg.given(r.option):                       # the layout wins
        if not ok and r.can_turn_off: cfg.off(r.option); warn(r.option, reason)
    elif ok: cfg.set(r.option, r.value(facts)); decide(r.option, value, capability)
    else:    decide(r.option, 'off', reason)

# shared pipelining driver, arch/common
struct Stage { kind: row | carry | exchange | whole; run(ctx, batch, r0, n); reads[]; writes[] }

step(ctx, batch, stages):
    pieces = batch.pipe_cut ? [(0, R), (R, T-R)] : [(0, T)]    # the cut comes from the scheduler, equal on all ranks
    for s in stages:
        exchange:   for p in pieces: lane 1 waits for lane 0's stage of p; s.run(p) on lane 1
        row, carry: for p in pieces, in order:
                      lane 0 waits for lane 1's exchange of p only; s.run(p) on lane 0
        whole:      lane 0 waits for all of lane 1; s.run(0, T)
    drain both lanes

# rad_lane_join waits for everything issued so far, so the driver interleaves the issue order:
#   compute A, [exchange A beside compute B], [exchange B beside next compute A] ...
# Checks that can fall back run on batch facts before anything is issued.
# A failure on one rank after that fails the step: the ranks would issue different exchanges.
# Every exchange of the step stays on lane 1, the embedding's included.
```

## Files

- New: `engines/radiance/components/feature-defaults/` (rules, facts, tests) and a small patch with the two calls
- `engines/radiance/components/serving`: RAM cache default in `serving.cpp`, helper rules, report reader (RSC55), plan key
- New: the pipelining driver for `arch/common`; then `rad0020`, `rad0025` to `rad0027`, `rad0030` and `rad0128` shrink to stage lists
- `engines/radiance/components/moe-remote`: prequeue for BF16 rows; `rad0002`: expert lists
- `tools/bigcherry`: gate and `onboard` commands, `feature-proofs.json`
- `engines/radiance/configs/*.yaml`: drop lines equal to the default, after each flip
- Owned elsewhere: RSC08 (hand-picked helper values), RSC44 (cache method), RSC46 (16/8), RSC49 (coverage), RSC55 (report), RSC56 to RSC58 (helpers), RHP20 (live moves), ENG18 (governor), ENG22 (drafting), NCK24 (NemoChonk pipelining)

## Validation

Smallest tests first, all without cards:

- Each rule against made-up facts: present, absent, stated on, stated off.
- Declare every shipped container with the component and no rule enabled: same settings, same graph, same plan key.
- Enable one rule: only the layouts named in its row of the flip table change. That table was read from source, layouts and logs, so this test checks it.
- A container with an unknown name and the same shapes gets the same defaults.
- A missing GPU kernel is reported as missing even when a CPU kernel exists.
- Pipelining driver: the launch list of the 27B and Glimmer is identical before and after the move.

On cards: the gate, for each default and each production model it reaches. Layouts that do not get a default keep their effective settings, shown by comparing the start report before and after.

## Effort & Risk

Large in total; each flip is small. Risks:

- A running service changes without anyone seeing it. The start report ships first.
- Rule 1 takes more host memory. The size must stay inside the limit for the largest layout, and the expert pool comes before it.
- Nearest resume and block verification change some replies. They need the output check, not only speed.
- The evidence for rules 2 and 4 is from the 27B on older engine versions. The Qwen4 and Glimmer runs behind rule 3 shared the host with CPU work.
- The 27B drafts a tree, and block verification may not accept one. One start answers it.
- The pipelining driver touches the two models that already work. Slice 2 stops if the launch lists differ.
- Four kinds of stage may not be enough for NemoChonk. Write its stage list on paper before slice 1 is fixed.

## Standards



## Acceptance Criteria

- [x] Every feature is classed with the condition that enables it
- [ ] Defaults come from capability; no layout needs to name a generic feature to get it
- [ ] A start states what is on, what is off and why, the exchange tuning included
- [ ] Each default flipped has a per-model record with no regression
- [ ] No main layout changed its effective behaviour without the owner's order
- [ ] A new model gets the generic features with no layout edits, shown on one model
- [ ] The pipelining schedule exists once, and 27B and Glimmer use it with unchanged launches

## Notes

2026-12-25: written by bigcherry-3. A second, independent survey by a planning agent agreed with the feature table and corrected two entries: the RAM cache default is a fixed 12 GiB and not `auto`, and Qwen4 and Flash-Next cannot use an uneven split. Both were then confirmed in the code.

2026-12-25, correction to flip 1 (RAM cache sized `auto`). `auto` is 1.5 times the GPU pool. The Flash-Next layouts with helpers now have a pool of 524,288 tokens, so `auto` gives 786,432 tokens (10.44 GiB with int8). The fixed 12 GiB holds 904,328 tokens on one engine card and 854,436 on two. The flip would make the RAM cache smaller there; only flashnext-4gpu-bf16i8 would gain (607,320 to 786,432 tokens). New rule: `auto` becomes the default for models that state nothing, and in the same PR every int8 Flash-Next layout that relies on the fixed size states `host-kv-mib: 12288`, so nothing shrinks. flashnext-4gpu-bf16i8 takes `auto` after a check of free host memory. The change of these layouts needs the owner's order.

2026-12-25. One remaining step: `feature-defaults` with the rules that are already proven (RAM cache size and the drafter window; step 5 and the first flips), bigcherry-2 after RSC48. Trials 3 to 12 are parked by the lead. The start report is RSC55. The shared pipelining driver (step 7) and `bigcherry onboard` (step 8) are dropped until the owner asks for them.

## Change Log

- 2026-12-24T20:43:14.192463+00:00 (created-by): Created by agent
- 2026-12-24T20:43:25.366711+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-24T21:12:33.358285+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T21:14:00.825737+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-25T10:06:21.407200+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.682040+00:00 (updated-by): Updated: section:notes
