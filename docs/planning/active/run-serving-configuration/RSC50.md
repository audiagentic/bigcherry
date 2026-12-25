---
id: RSC50
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-23T22:48:21.825364+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: M
priority: P1
---

# Production is one best layout per model; everything else is a test layout

## Description

**The owner's rules, 2026-12-24**

- A layout goes to production only when the owner orders it. Every other layout is a test layout, and there will be many.
- Production is one layout per model, the best one: IQ8 weights where the model fits, IQ4 only for the largest; 16/8 cache (bf16 keys, int8 values); the largest cache that costs no speed; every feature that makes it faster; all useful cards, three or four.
- Layouts with fewer cards or a step on the way are tests.
- Until a target passes its bar, the model's best present layout holds the production place.

How layouts live outside the release is RSC52. The cache sizes are RSC53, and three cards against two on Glimmer is GLM15.

### Targets

| Model | Holds the place now | Target | Missing |
|---|---|---|---|
| 27B IQ8R | qwen27b-tp3-long-q8: three cards, 16/8, 930,752 tokens | The same layout, improved | Block verification and adaptive draft depth |
| NemoChonk IQ8R | nemochonk-tp3-xtx: three cards, BF16, 1,243,872 tokens | The same cards at 16/8 with a larger cache | 16/8 kernels and quality; experts assigned by use; RAM cache; pipelined prefill; nearest resume |
| Flash-Next IQ4 | flashnext-4gpu: four cards, 8/8, 1,048,576 tokens | Four cards at 16/8: flashnext-tp2xtx, if it wins the comparison below | Five XTX cache rows; proof of return from RAM; block verification and adaptive depth; pipelined prefill if its bound passes |
| Glimmer IQ8R | glimmer15-tp2-xtx-iq8r: two cards, 16/8, 1,567,472 tokens | glimmer15-tp3-iq8r at 16/8 | Speed with several clients; 16/8 rows on both card types; nearest resume; skipped snapshots |
| Qwen4 IQ8R | qwen4-tp2-xtx-iq8r: two cards, 8/8, 262,144 a session, 1,048,576 after #3632 | Two cards at 16/8 first; three cards only if they are not slower | 16/8 rows (written); RAM cache and drafter state; block verification and adaptive depth; a three-card form that wins |
| DeepSeek | none | Later; no layout, and no container in the model store | Its kernels are kept (KSR11) |

**Where the rules pull apart**

- **Qwen4.** Every use of a third card so far was slower. Three engine cards: 14.35 ms a step against 13.65 (December, older release). R9700 as helper: 18.1 against 10.9. Its weights are 54 GiB, so two cards keep some experts in host memory at a full cache, and that has not cost step time so far.
- **Flash-Next.** With the R9700 as engine, 16/8 at full length does not start: the experts would get 0.4 GiB of the 2.7 they need. With the two XTX as engine, the cache is shared by two cards and should fit. That layout uses all four cards too.
- **NemoChonk.** The container has IQ8R for the main weights and 4-bit experts. Experts at 8 bits would not fit on the cards.
- **RX 6900 XT.** It cannot be an engine card. It helps Flash-Next only: as a helper for NemoChonk it was slower, and the 27B and Glimmer have no experts to hand off.

## Steps

Design and review: bigcherry-3. Owners are proposals; the lead assigns.

**Folder and rules**

1. The rules below as tests, and the index, in the PR that moves the layouts (RSC52 step 1). bigcherry-4, after #3632. Files in production: the five that hold the places now. M.

**Targets, in order of what is closest**

| Order | Model | Step | Owner |
|---|---|---|---|
| 2 | NemoChonk | RAM cache (in work) | bigcherry-2 |
| 3 | NemoChonk | 16/8: kernel test, then quality, then the test layout | bigcherry-4, NCK25 |
| 4 | NemoChonk | Larger cache with experts assigned by use | codex-nck13, RSC53 |
| 5 | 27B | Block verification, then adaptive depth | codex-rum64-212, ENG22 |
| 6 | Qwen4 | 16/8 rows and layout on two XTX | bigcherry-4, after KSR11 steps 1 to 3 |
| 7 | Qwen4 | RAM cache and drafter state | bigcherry-2, RSC49 |
| 8 | Flash-Next | Compare flashnext-4gpu and flashnext-tp2xtx, both 8/8 and 1,048,576 tokens | bigcherry-4 |
| 9 | Flash-Next | Five XTX rows, then the 16/8 layout, if step 8 favours tp2xtx | codex-rum64-212, after KSR11 step 6 |
| 10 | Glimmer | Trace, split and prompt step on three cards | bigcherry-4, GLM15 steps 1 to 3 |
| 11 | Glimmer | 16/8 rows for three cards | bigcherry-2, GLM09, after KSR11 step 5 |
| 12 | NemoChonk | Pipelined prefill | codex-nck13, NCK24 |
| 13 | Qwen4 | Bound for a third card, below | bigcherry-3 |
| 14 | Qwen4, Flash-Next | Block verification and adaptive depth | codex-rum64-212, ENG22 |

Each model's steps run in this order; different models run side by side where owners and cards allow.

15. **Other 16/8 test layouts.** qwen4-r9700-iq4r-bf16i8 can start now and tests the R9700 kernels. bigcherry-4, with step 1. S.

## Detailed Solution & Technical Design

### Rules, each kept by a test

Paths are those of RSC52: `layouts/radiance/production` and `layouts/radiance/test`.

| Rule | How it is kept |
|---|---|
| Production is what the owner ordered | `[production]` in the index names one layout for each model, with the date of the order. The test fails when it and the files differ, or when a model has two |
| Only test layouts may name an experimental kernel library | The test reads `experimental = true` from component.toml. This replaces KSR11's guard |
| A name exists once across both folders | A duplicate could start the wrong layout |
| A variant says what it changes | The existing `variant-of` and `differs` test covers both folders. The parent may be in either |
| A test of the cache format changes nothing else that matters | A variant that changes `kv-cache-dtype` may not list `max-num-seqs`, `max-model-len` or `kv-cache-tokens`, unless its index entry says that the parent's cache does not fit |
| Moving a layout loses no check | Kernel checks read both folders |

A proven kernel stays in the shipped libraries as long as any layout uses it (KERNEL_LIBRARIES.md rule 8). So most test layouts start with a normal release.

### Finding a layout again

`index.toml` holds what the YAML cannot say:

```toml
[test.qwen4-tp2-xtx-iq8r-bf16i8]
question = "Is 16/8 as fast as 8/8 with a full-length cache?"
plan = "RSC50"
state = "new"          # new, starts, eligible, rejected
checked = ""           # release and date of the last start
evidence = ""
```

The existing command `bigcherry layout list` prints it with the model, cards, cache format and differences from the YAML, by model, production first. The table in the folder's README is written by the same code, and a test fails when it is stale.

A test variant's name starts with its parent's name, then says what differs. Existing names stay. Starting by name: `bc-model start NAME` (RSC52).

### 16/8 layouts

| New test layout | Can start |
|---|---|
| qwen4-r9700-iq4r-bf16i8 | Yes; kernels are there |
| qwen4-tp2-xtx-iq8r-bf16i8 | After five finished rows are in libr3d-exp |
| nemochonk-tp3-xtx-bf16i8 | In a build with rad0127, after NCK25's kernel test. Its kernels go to libr4d-exp, since attention runs on the R9700 |
| flashnext-tp2xtx-bf16i8 | After five new XTX rows (12 queries a key, page size 4) |
| glimmer15-tp3-iq8r-bf16i8 | After GLM09's rows |

A file is added when the layout can start. If a start is refused for memory, record the shortfall instead. The other combinations of models and cards are steps on the way and get a 16/8 layout only when a question needs one.

When KSR11 step 5 moves the three R9700 Qwen4 rows to libr4d-exp, the same PR adds that library to qwen4-r9700-iq4r-bf16i8.

### Flash-Next: which four-card layout

Both use all four cards. flashnext-4gpu has the R9700 as engine and holds the place. flashnext-tp2xtx has the XTX pair as engine and the other two as helpers.

| At 8/8 and 1,048,576 tokens | flashnext-4gpu | flashnext-tp2xtx |
|---|---|---|
| Experts read from host memory | 7.53 GiB | 1.30 GiB a card |
| Cache of the same length at 16/8 | refused | about 3.4 GiB a card more than 8/8 |
| Speed at this length | not measured side by side | not measured side by side |

The two use different containers, so compare quality too. Run A B B A with Gate E's load at 1, 2, 4 and 8 clients and a cold 32K prompt. The long-context setting (YaRN) must be the same in both.

If flashnext-4gpu is clearly faster, the owner chooses: it at 8/8 with the full length, or at 16/8 with up to 862,444 tokens.

### Qwen4: is there a third-card layout worth building

Measured forms that lost: an even three-way split, and the R9700 as helper with several shares. One form is untested: the R9700 holds the cache and does the attention, and the XTX pair keeps the experts, as on NemoChonk. It gives the most cache. An earlier review called it a gain in capacity and not in speed.

Bound without a card: from recorded kernel times, add up the slowest card's work and the exchanges for 1, 8 and 64 rows. Go on only if the estimate is at least 5% below two cards at 8 clients. Otherwise the two-card layout is the best one for this model, and the owner is told so with the figures.

### Eligible for production

1. Its kernels pass KSR11's bar and are in a shipped library.
2. It is at least as fast as the layout that holds the place at 1, 2, 4 and 8 clients and for a cold prompt, beyond the spread of repeats, and better in at least one measure.
3. Quality passes RSC46's acceptance. NemoChonk uses NCK25's paired test; Flash-Next and Qwen4 replay the recorded expert route.
4. Resumed replies equal cold ones: same greedy text, and token scores within the spread of two cold runs. Cover returns from card memory and from RAM.
5. Its cache is the largest free size of RSC53.
6. Each feature it switches on was seen acting in a run (RSC49's report).

The state becomes `eligible`, and the lead shows the owner the figures. On the order, one PR moves the file and changes the index. The former layout becomes a test layout.

If a target is better in some measures and worse in others, it is not eligible by itself. The owner decides with the figures.

A rejected layout keeps its file and the reason until the owner agrees to delete it.

### What the move changes for saved launches

The five that hold the places include flashnext-4gpu, glimmer15-tp2-xtx-iq8r and qwen27b-tp3-long-q8, which saved launches of this host use. Test layouts stay available by name, so a launch does not break when its layout moves. The launch `qwen27b` names qwen27b-tp3-q8, which #3632 deletes.

## Code Samples & Guidance

```text
PROD = layouts/radiance/production/*.yaml     TEST = layouts/radiance/test/*.yaml
INDEX = layouts/radiance/index.toml
EXP = {c.name for c in components if c.experimental}      # empty until KSR11 step 1

test production:  names(PROD) == names(INDEX.production); one per model; each has an order date
test names:       names(PROD) & names(TEST) == {}
test index:       names(TEST) == names(INDEX.test); the plan item exists; state is one of four
                  eligible or rejected has evidence; README table == render(INDEX, PROD, TEST)
test libraries:   for f in PROD:  kernels(f) & EXP == {}
test variants:    for f with variant-of: changed_paths(f, parent) == differs(f)
                  a changed kv-cache-dtype comes without session or cache size changes
                  unless INDEX says parent-cache-does-not-fit
```

Each test gets one mutation that must fail: a second production layout for a model, a duplicate name, an experimental library in production, a changed session count, a stale table.

## Files

- layouts/radiance: production, test, index.toml, README.md (created by RSC52 step 1)
- tools/bigcherry/cli/layout_cmds.py: `list` with the index, and the README table
- tools/tests/release/test_native_profiles.py and the kernel list tests: both folders
- docs/reference/engines/radiance/models: each model page names its production layout and its target

## Validation

Smallest disproving test for each new layout, without a card: declare it with the build it will use. Every attention and cache-store step on every rank names a GPU kernel, and everything else is chosen as in the parent.

Then one start under the gpu lease with 8 sessions, a short greedy reply cold and resumed, and the record of tokens held, experts in host memory and kernels issued. Only then speed and quality.

The rules: each test fails on its mutation. Moving a layout between the folders changes neither its settings nor its kernels.

## Effort & Risk

Step 1 and the 16/8 layouts with finished rows are small. The large parts are NCK24, GLM09 and the Flash-Next rows, which exist as plans.

Risks:
- Much of this needs the same cards. Steps for different models queue behind each other.
- Features are measured one by one, but a target switches all of them on. The final run compares the whole layout, and a loss there means taking features out again.
- Test layouts are not started at each release. The offline kernel checks still cover them, and the index shows the last start.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 8, 9 and 11
- engines/radiance/configs/README.md: whole-file variants, no `--set`
- No engine setting, model name or hand-picked constant is added
- Sessions are not shortened to make a layout fit

## Acceptance Criteria

- Production holds one layout for each model, each with the owner's order, and a test keeps it so.
- Each target of the table is in production, or its figures and the remaining cause are with the owner.
- `bigcherry layout list` shows every layout with purpose, state and last start.
- No layout entered or left production, and no production layout changed its cache format, without the owner's order.

## Notes

2026-12-24 (AEDT): created on the owner's direction. Kernels: KSR11. State of 16/8 per model and the acceptance figures: RSC46.

Open for the owner: whether any layout in the last table should move out of the release.

2026-12-24 (AEDT): created on the owner's direction, and revised the same day after the owner's rule that production is a small set only the owner adds to. Kernels: KSR11. State of 16/8 per model and the acceptance figures: RSC46.

Open: the owner's list of production layouts. Step 3 waits for it.

2026-12-24 (AEDT): created on the owner's direction and revised the same day: test by default, then one best layout for each model, then layouts outside the release (RSC52). Kernels: KSR11. 16/8 by model: RSC46. Features by layout: RSC49.

Figures: Gate E of 2121.1.1; session limits of 2026-12-24 in #3632; docs/evidence/2026-12-16-qwen4-iq8r-layouts; docs/evidence/2026-12-23-nck22-matrix.

The five names that hold the places come from applying the owner's rule to the present layouts.

2026-12-25 (AEDT): the owner confirmed the split (passed on by the lead): production is qwen27b-tp3-long-q8, nemochonk-tp3-xtx, flashnext-4gpu, glimmer15-tp2-xtx-iq8r and qwen4-tp2-xtx-iq8r; all other layouts are test layouts. This closes "the owner's list of production layouts" above. Step 1 (the rules as tests, and the index) is in the PR that moves the layouts. Step 15 is not in it. Step 1 stays open (review of the PR): no test yet for the cache-format rule, for an index entry's plan item existing, or for a generated README table, and every index entry says state "new" with an empty `checked` although several have been started.

Install order: the first release with the layout split is not installed on the host before the dashboard repository's PR 88 (bc-model expands @layouts/ as well as @bundle/) is merged and in the running image. The new script also works with older releases.

2026-12-25. One remaining step: the PR that moves the layouts into production and test, with the index and its test (step 1, together with RSC52 step 1), bigcherry-4. It waits for the owner to confirm the five production layouts by name. New layouts that take a place are decided in their own items.

## Change Log

- 2026-12-23T22:48:21.825364+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:49:04.050548+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-23T22:52:46.555031+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-23T23:01:35.854707+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T10:19:11.271072+00:00 (updated-by): Updated: section:notes
