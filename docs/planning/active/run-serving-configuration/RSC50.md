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

# Experimental layouts in one folder that never ships, and a 16/8 test layout for each model

## Description

The owner wants 16/8 layouts (bf16 keys, int8 values) to try on all our models, kept apart from the production layouts.

**The folder exists.** `engines/radiance/configs/candidates/` is already for experiments, and the release never packs it: the release takes only the YAML files directly in `configs/`. This item keeps that folder instead of adding a second one, and turns the habit into tested rules. Its name stays, because about 20 documents and tests link to it.

**The layouts.** One 16/8 test layout for each model and set of engine cards that has none. A file is added only when the layout can start.

| Model and engine cards | New file in `candidates/` | Parent | Can start |
|---|---|---|---|
| Qwen4 IQ4R, R9700 | qwen4-r9700-iq4r-bf16i8 | qwen4-r9700-iq4r | Kernels are there. It started with 4 sessions; not yet tried with a cache of 1,048,576 tokens |
| Qwen4 IQ8R, two XTX | qwen4-tp2-xtx-iq8r-bf16i8 | qwen4-tp2-xtx-iq8r | After the five finished rows on node/rsc46-xtx are in libr3d-exp (KSR11 steps 1 to 3) |
| Qwen4 IQ8R, two XTX, R9700 helper | qwen4-tp2-xtx-iq8r-r9700-helper-bf16i8 | the same without -bf16i8, added by #3632 | Same five rows. The owner asked for this layout in RSC46 |
| NemoChonk, three cards | nemochonk-tp3-xtx-bf16i8 | nemochonk-tp3-xtx | Only in a build with rad0127, after NCK25's kernel test |
| Flash-Next, two XTX and R9700 helper | flashnext-tp2xtx-r9700-bf16i8 | flashnext-tp2xtx-r9700 | Not yet: five XTX rows have to be written (RSC46 step 3) |
| Glimmer, three cards | glimmer15-tp3-iq8r-bf16i8 | glimmer15-tp3-iq8r | Not yet: rows missing on both card families (GLM09) |

No new file is needed for the 27B or two-card Glimmer, which serve 16/8. Flash-Next with the R9700 as engine has flashnext-4gpu-bf16i8. Its other helper variants and flashnext-r9700 use the same engine card and the same kernels, so further copies would test nothing new. The same holds for qwen4-tp2-xtx-iq4r and the two-helper Qwen4 layout beside the two in the table.

## Steps

Order is by what can start first. Design and review: bigcherry-3.

1. **Folder rules and the first layout.** bigcherry-4, after #3632 merges, because the parents change there. The tests under Detailed Solution, the README, and qwen4-r9700-iq4r-bf16i8. S.
2. **Qwen4 on two XTX.** bigcherry-4, after bigcherry-2 finishes KSR11 steps 1 to 3. One PR with the five rows in libr3d-exp and both layouts. S, as the rows are written and checked.
3. **NemoChonk.** bigcherry-4, after NCK25's kernel test passes. The kernels of rad0127 go to libr4d-exp, since attention runs on the R9700; its model part stays a patch in the experiment recipe. M.
4. **Flash-Next on two XTX.** codex-rum64-212, after KSR11 step 6. Five rows at 12 queries a key and page size 4, in libr3d-exp, then the layout. M.
5. **Glimmer on three cards.** bigcherry-2, after KSR11 step 5, under GLM09. Rows in libr3d-exp and libr4d-exp, the model's check for 8 queries a key, then the layout. L.
6. **Promotion or rejection** of each layout, on its own evidence. No default changes in steps 1 to 5.

KSR11 step 5 moves the three R9700 Qwen4 rows to libr4d-exp. The same PR adds that library to qwen4-r9700-iq4r-bf16i8, or the layout stops starting.

## Detailed Solution & Technical Design

### Rules for `configs/candidates/`

| Rule | How it is kept |
|---|---|
| Never in a release, the installer or the names an installed bc-serve finds | All three read the top level of `configs/` only. A test compares the packed list with the folder, so a later recursive search fails |
| Never in Gate E | A test checks that no name in its layout list is a file in this folder |
| The only place that may name an experimental library | A test finds libraries with `experimental = true` in component.toml and fails if any other layout lists one. This replaces KSR11's guard, which also refused candidates |
| A file name exists once across both folders | A test. `--configs` takes the first match, so a duplicate could start the wrong layout |
| A variant says what it changes | The existing `variant-of` and `differs` test also covers this folder and finds the parent in either one |
| A 16/8 test layout never shortens sessions | A variant that changes `kv-cache-dtype` may not list `max-num-seqs`, `max-model-len` or `kv-cache-tokens` in `differs` |

The last rule applies to files in this folder that have a parent. The six NemoChonk candidates have none and stay as they are.

### A 16/8 layout

A full copy of the parent with these differences and no others:

```yaml
server:
  kernels: libr3d-exp,<the parent's list>    # only when the rows live there
models:
  <id>:
    kv-cache-dtype: bf16_i8
x-bigcherry:
  description: "<parent> with a 16/8 cache; experiment, RSC50"
  variant-of: "<parent>"
  differs: ["models.<id>.kv-cache-dtype", "server.kernels"]
```

A change to the parent that is not copied fails the variant test, so test layouts do not go stale.

### Starting one

`bc-serve start NAME --configs engines/radiance/configs/candidates`, under the gpu lease. A layout that names an experimental library needs KSR11's test home. With a release it must be refused with the name of the missing library, before anything is loaded on a card. Step 2 checks that message and adds it if the start fails less clearly.

### Memory

16/8 takes about 1.5 times the memory of 8/8, and sessions keep their full length. The rest has to come from the experts, which then move to host memory or a helper.

For qwen4-r9700-iq4r the measured size is 17,098 bytes a token against 11,482. A cache of 1,048,576 tokens is then 16.7 GiB against 11.2, so about 5.5 GiB more experts leave the card. It may start and be slower; the run decides.

If a start is refused, record the shortfall and do not add the file. Flash-Next on the R9700 is known to be refused at full length. flashnext-4gpu-bf16i8 therefore lets the cache take what fits, 862,444 tokens at the last check.

### Promotion

Promotion is a move, never a copy. In one PR:

1. The rows it uses pass KSR11's bar and move to the shipped library.
2. The layout passes RSC46's acceptance for quality, retrieval, speed and capacity, 16/8 against its parent.
3. Resumed replies equal cold ones: the same conversation answered from a cached prefix and from an empty cache gives the same greedy text and token scores within the spread of two cold runs. Cover a resume from VRAM and, where the layout has it, from RAM.
4. Default formats change by editing the parent and deleting the test file. Only when the owner wants both does the file move up to `configs/`.

For KL the bar is a mean of at most 0.003, except where the model cannot be judged that way. NemoChonk needs NCK25's paired test, and Flash-Next and Qwen4 need the recorded expert route replayed.

A rejected layout is deleted with its figures and reason in RSC46. Its rows follow KSR11.

### Shipped layouts that do not look like production

A proposal for the owner. Nothing moves in this item. A moved layout is no longer in a release, so it can only be started from a checkout. Names are as they stand after #3632.

| Layout | Why it looks like a test |
|---|---|
| flashnext-4gpu-bf16i8 | Its description says it is not the default |
| flashnext-2xtx, -combine, -rdna2-head, -rdna2-tail, -rdna2-tail-combine | Five steps towards flashnext-4gpu; the last has the same settings |
| qwen27b-tp3-long-q8-bf16 | The bf16 reference for its 16/8 parent |
| qwen4-tp2-xtx-iq8r-r9700-helper, -r9700-6900xt-helpers | The parent's description says a helper card makes it slower |
| flashnext-r9700 | Serves one session at a time until its step size is fixed (#3632) |

The other twelve look like production: flashnext-4gpu, flashnext-tp2xtx, flashnext-tp2xtx-r9700, both Glimmer layouts, nemochonk-tp3-xtx, qwen27b-2xtx, qwen27b-tp3-long-q8, qwen27b-tp3-q8-capacity, qwen4-r9700-iq4r, qwen4-tp2-xtx-iq4r and qwen4-tp2-xtx-iq8r.

## Code Samples & Guidance

```text
TOP = configs/*.yaml          CAND = configs/candidates/*.yaml
EXP = {c.name for c in components if c.experimental}      # empty until KSR11 step 1

test release:    packed layouts == names(TOP);  names(TOP) & names(CAND) == {}
test gate e:     LAYOUTS in gate-e.sh is a subset of names(TOP)
test libraries:  for f in TOP + examples + lab layouts:  kernels(f) & EXP == {}
test variants:   for f in TOP + CAND with variant-of:
                     base = the file of that name in TOP or CAND; fail if none
                     changed_paths(f, base) == differs(f)
                 for f in TOP: base must be in TOP      # a release holds the parent
                 for f in CAND that changes kv-cache-dtype:
                     differs(f) has no max-num-seqs, max-model-len, kv-cache-tokens
```

Each test gets one mutation that must fail: a duplicate name, an experimental library in a shipped layout, a changed session count.

## Files

- engines/radiance/configs/candidates: README.md and the new layouts
- engines/radiance/configs/README.md: one line that points to the folder
- tools/tests/release/test_native_profiles.py: release list, names, variants, sessions
- tools/tests/release/test_shipped_configs_list_every_library_for_their_card.py: experimental libraries
- tools/bigcherry/engine_adapters/radiance_kernel_reach.py already reads both folders; its test compares against every YAML and needs no change
- docs/planning/active/tuning-kernel-specialisation/KSR11.md: guard wording

## Validation

Smallest disproving test first, without a card: declare each layout with the build it will use. Every attention and cache-store step on every rank names a GPU kernel, and everything else is chosen as in the parent. If a kernel is missing, the file is not added.

Then, per layout:

1. The folder tests and their mutations.
2. One start under the gpu lease with 8 sessions and the parent's cache size. Record tokens held, experts in host memory and the kernels issued.
3. A short greedy reply, once cold and once resumed.
4. For a layout with an experimental library: a start with a normal release is refused and names the library.

Also pack a release and list it: no file from the folder and no experimental library.

Stop rules: a layout starts only with fewer or shorter sessions; a shipped layout selects another kernel; a release contains a file from the folder.

## Effort & Risk

Steps 1 and 2 are small. Steps 4 and 5 are kernel work that RSC46 and GLM09 already hold.

Risks:
- Qwen4 on the R9700 may lose decode speed with 5.5 GiB more experts in host memory. That is a result to report, and the parent stays on 8/8.
- Test layouts that are never decided pile up. Each names its plan item, and closing the item promotes or deletes the file.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 8, 9 and 11
- engines/radiance/configs/README.md: whole-file variants, no `--set`
- No engine setting, model name or hand-picked constant is added
- Sessions are not shortened to make a layout fit

## Acceptance Criteria

- The rules in the table are tests, and each fails on its mutation.
- Each row of the layout table has a file that started, or a recorded reason with the missing rows or memory.
- A release contains no candidate layout and no experimental library.
- No shipped layout changed or moved, except by a promotion with its evidence or by the owner's decision.

## Notes

2026-12-24 (AEDT): created on the owner's direction. Kernels: KSR11. State of 16/8 per model and the acceptance figures: RSC46.

Open for the owner: whether any layout in the last table should move out of the release.

## Change Log

- 2026-12-23T22:48:21.825364+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:49:04.050548+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
