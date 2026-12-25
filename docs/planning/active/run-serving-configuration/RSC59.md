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

**Scope since 2026-12-25: two defaults, `host-kv-mib` and `checkpoint-draft-window`.** Every other rule in the design below is parked. No rule engine and no new component: each default is decided where its value is already worked out.

1. [x] Feature table and classes, checked against start logs: bigcherry-3.
2. [x] Review of this design by the lead.
3. [ ] **RAM cache size**, in bc-serve. One PR. bigcherry-2. S.
4. [ ] **Drafter window in snapshots**, one small radiance patch. One PR. bigcherry-2. S.

Both can be written without cards. Neither changes a production layout, which the tests show. Review: codex-rum64-212 for the design, bigcherry-3 for the code.

Parked by the lead: trials 3 to 12 and their rules. Dropped until the owner asks: the shared pipelining driver and `bigcherry onboard`. The start report is RSC55.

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

**Rule 1, `memory.host-kv-mib` not stated.** Keep today's 12,288 MiB, unless 1.5 times the card cache is more; then use `auto`. So no layout gets less than today. The choice is made after the measuring start, which is the same in both cases (it uses the staging probe), so no extra start is needed and the plan key does not change.

```cpp
// serving.h, Resolved: true when provenance of memory.host_kv_mib is schema-default
bool host_kv_unstated = false;     // set in resolve(), before the value is projected

// ledger.cpp
Json unstated_host_kv(const HostKvDemand& d, uint64_t fixed_mib, const std::string& auto_expression) {
    // no room and no checkpoint cap: compare what each setting asks for
    if (!d.slot_bytes || !d.block_tokens) return fixed_mib;          // unchanged: sized to 0 with its reason
    return host_kv_target_mib(d, "auto", auto_expression) > fixed_mib ? Json("auto") : Json(fixed_mib);
}
// host_kv_target_mib: the target_mib computation of size_host_kv, moved to a function both use

// manifest_writer.cpp, before measured_host_kv(r, ...)
if (r.host_kv_unstated)
    r.host_kv_request = unstated_host_kv(demand_of(r, *plan), 12288 /* the schema default */, auto_expression);
// keep host_kv_unstated across the later resolve(opts, ...), which sees a stated number
```

The log line and the provenance say `not stated: 12288 MiB, 1.5x kv is less` or `not stated: auto`.

| Written in the layout | Result |
|---|---|
| nothing | the larger of 12,288 MiB and `auto`, limited by free host memory |
| `0` | off, no warning |
| `auto` | 1.5 times the card cache, as today, also when that is less than 12,288 |
| `12288` | 12,288, as today |
| `2x session` and the like | as today |

**Rule 2, `checkpoint-draft-window` not stated.** On when the drafter has a window of its own that no snapshot carries yet.

```cpp
// engine.h, beside drafter_window_snap; the capability without the flag
bool drafter_window_optional(const Program& p) const {
    return cfg_.n_spec > 0 && p.drafter.kind == RAD_DRAFT_BLOCK && p.drafter.depth > 0 &&
           drafter_has_window_group(p) &&      // a KV group with drafter && kind == RAD_KV_WINDOW
           !window_snapshots(p, cfg_) &&       // else it is carried already (Glimmer)
           has_linear_state(p) && cfg_.prefix_cache && cfg_.checkpoint_interval > 0;
}
// engine_bringup.cpp: once, after the final n_spec and after declare, before the first
// set_drafter_window_snapshot probe. The scheduler reads the same cfg_ value later.
if (!cfg_.given.count("--checkpoint-draft-window")) {
    const bool on = drafter_window_optional(ranks_[0]->program);
    cfg_.checkpoint_draft_window = on;
    decide("--checkpoint-draft-window", onoff(on), on ? "the drafter keeps its own window" : reason);
}
// A stated value is left alone. `false` never warns. `true` without the capability keeps today's warning.
```

In the same PR `qwen4-r9700-iq4r` states `checkpoint-draft-window: false`. It is the one layout that would change, and its RAM cache and window wait for RSC61.

## Files

- Rule 1: `engines/radiance/components/serving/ledger.{h,cpp}`, `serving.{h,cpp}`, `manifest_writer.cpp`, their tests, `layouts/radiance/README.md`
- Rule 2: `engines/radiance/patches/rad0142_draft_window_default/` (check the number is still free), touching `core/engine.h`, `core/engine_bringup.cpp`, `core/config.cpp` (help text); `layouts/radiance/test/qwen4-r9700-iq4r.yaml`

## Validation

**Rule 1, without cards.** Ledger and resolver tests with made-up plans:

| Case | Expected |
|---|---|
| nothing stated, `auto` would be 10,691 MiB (flashnext-4gpu) | 12,288 through the fixed path; manifest, checkpoint slots and provenance value equal to main's |
| nothing stated, `auto` would be 15,900 MiB | same result as `auto` |
| nothing stated, `auto` exactly 12,288 | fixed |
| nothing stated, too little free memory | the size that fits, with the reason |
| nothing stated, no paged cache | 0 with the reason, no warning |
| `0`, `auto`, `12288`, `2x session` | manifest equal to main's |
| a stored measurement from before the change | reused; the plan key is unchanged |

**Rule 2, without cards.** Declared models with: block drafter with a window and linear state (on), the same with no linear state (off), a window the model carries anyway (off, still carried), no drafter, a serial drafter, prefix cache off, checkpoint interval 0. For each: not stated, `true`, `false`. `false` in the YAML must count as stated; check this first, because the option is a flag. The first memory probe and the scheduler must see the same value.

**Both.** Explain or declare every layout before and after. Only these may change: `flashnext-4gpu-bf16i8` (RAM cache about 15.5 GiB, a test layout). All five production layouts: no difference at all.

**On cards.** One start of flashnext-4gpu-bf16i8 to confirm that the larger RAM cache fits beside three helpers, added to a run that is needed anyway. If it does not fit cleanly, that layout states 12288. No other card time.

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

- [x] Every feature is classed with the condition that enables it.
- [ ] A model that states nothing gets a RAM cache of at least today's size, and of 1.5 times its card cache when that is more.
- [ ] A block drafter with its own window keeps it in snapshots without a line in the layout.
- [ ] A stated value always wins; a stated off gives no warning.
- [ ] The start log names each of the two values and why.
- [ ] No production layout changes, shown by comparing manifests and engine settings before and after.
- [ ] No rule reads a model, container or layout name.

## Notes

2026-12-25: written by bigcherry-3. A second, independent survey by a planning agent agreed with the feature table and corrected two entries: the RAM cache default is a fixed 12 GiB and not `auto`, and Qwen4 and Flash-Next cannot use an uneven split. Both were then confirmed in the code.

2026-12-25, correction to flip 1 (RAM cache sized `auto`). `auto` is 1.5 times the GPU pool. The Flash-Next layouts with helpers now have a pool of 524,288 tokens, so `auto` gives 786,432 tokens (10.44 GiB with int8). The fixed 12 GiB holds 904,328 tokens on one engine card and 854,436 on two. The flip would make the RAM cache smaller there; only flashnext-4gpu-bf16i8 would gain (607,320 to 786,432 tokens). New rule: `auto` becomes the default for models that state nothing, and in the same PR every int8 Flash-Next layout that relies on the fixed size states `host-kv-mib: 12288`, so nothing shrinks. flashnext-4gpu-bf16i8 takes `auto` after a check of free host memory. The change of these layouts needs the owner's order.

2026-12-25. One remaining step: `feature-defaults` with the rules that are already proven (RAM cache size and the drafter window; step 5 and the first flips), bigcherry-2 after RSC48. Trials 3 to 12 are parked by the lead. The start report is RSC55. The shared pipelining driver (step 7) and `bigcherry onboard` (step 8) are dropped until the owner asks for them.

2026-12-25, scope and pseudocode cut to the two proven defaults after codex's review. The earlier pseudocode still switched on parked rules and warned when a layout said off. The rule engine, its component and its tests are not built: two decisions do not need one. The correction of flip 1 above changes with it: the int8 Flash-Next layouts do not have to state 12288, because the default is now never less than that. So this needs no change to a production layout and no owner's order. The sections on the other flips, helpers, pipelining, onboarding and generated kernels stay as a record and are not work to do.

## Change Log

- 2026-12-24T20:43:14.192463+00:00 (created-by): Created by agent
- 2026-12-24T20:43:25.366711+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-24T21:12:33.358285+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T21:14:00.825737+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-25T10:06:21.407200+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.682040+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:10:39.147597+00:00 (updated-by): Updated: section:steps, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-25T11:10:39.222960+00:00 (updated-by): Updated: section:notes
