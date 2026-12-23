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

# Test layouts by default, a small production set, and a 16/8 test layout for each model

## Description

**The owner's rule, 2026-12-24.** A layout goes to production only when the owner wants it there. Production is a small set that the owner names. Everything else is a test layout, and there will be many.

| | Production | Test |
|---|---|---|
| Folder | `engines/radiance/configs/` | `engines/radiance/configs/candidates/` |
| Who adds one | the owner's order only | anyone, with a plan item |
| In the release | yes | never |
| Started by Gate E | every one | never |
| Experimental kernel libraries | never | allowed |
| Started with | `bc-serve start NAME`, or bc-model | `bigcherry layout start NAME` from a checkout |

The test folder exists already and keeps its name, because about 20 documents and tests link to it.

**16/8 test layouts.** The owner wants 16/8 (bf16 keys, int8 values) to try on all our models. One file for each model and set of engine cards that has none, added only when it can start.

| Model and engine cards | New test layout | Parent | Can start |
|---|---|---|---|
| Qwen4 IQ4R, R9700 | qwen4-r9700-iq4r-bf16i8 | qwen4-r9700-iq4r | Kernels are there. It started with 4 sessions; not yet tried with a cache of 1,048,576 tokens |
| Qwen4 IQ8R, two XTX | qwen4-tp2-xtx-iq8r-bf16i8 | qwen4-tp2-xtx-iq8r | After the five finished rows on node/rsc46-xtx are in libr3d-exp (KSR11 steps 1 to 3) |
| Qwen4 IQ8R, two XTX, R9700 helper | qwen4-tp2-xtx-iq8r-r9700-helper-bf16i8 | the same without -bf16i8, from #3632 | Same five rows. The owner asked for this layout in RSC46 |
| NemoChonk, three cards | nemochonk-tp3-xtx-bf16i8 | nemochonk-tp3-xtx | Only in a build with rad0127, after NCK25's kernel test |
| Flash-Next, two XTX and R9700 helper | flashnext-tp2xtx-r9700-bf16i8 | flashnext-tp2xtx-r9700 | Not yet: five XTX rows have to be written (RSC46 step 3) |
| Glimmer, three cards | glimmer15-tp3-iq8r-bf16i8 | glimmer15-tp3-iq8r | Not yet: rows missing on both card families (GLM09) |

The 27B, two-card Glimmer and Flash-Next with the R9700 as engine have 16/8 layouts already. Other variants of the models above use the same engine cards and kernels, so copies would test nothing new.

## Steps

Design and review: bigcherry-3. Implementers are proposals; the lead assigns.

1. **Rules, index and first layout.** bigcherry-4, after #3632 merges, because the parents change there. The tests and `index.toml` under Detailed Solution, and qwen4-r9700-iq4r-bf16i8. M.
2. **Start by name.** codex-nck13. The `bigcherry layout` command exists (list, show, env): extend `list` and add start, status and stop. S. Independent of step 1 apart from the index columns.
3. **Production set.** Waits for the owner's list. bigcherry-4. One PR: move every other layout, make Gate E read the bundle, update the references. M. No layout moves before that list.
4. **Qwen4 on two XTX.** bigcherry-4, after KSR11 steps 1 to 3. One PR with the five rows in libr3d-exp and both layouts. S, as the rows are written and checked.
5. **NemoChonk.** bigcherry-4, after NCK25's kernel test passes. The kernels of rad0127 go to libr4d-exp, since attention runs on the R9700; its model part stays a patch in the experiment recipe. M.
6. **Flash-Next on two XTX.** codex-rum64-212, after KSR11 step 6. Five rows at 12 queries a key and page size 4, in libr3d-exp, then the layout. M.
7. **Glimmer on three cards.** bigcherry-2, after KSR11 step 5, under GLM09. Rows in libr3d-exp and libr4d-exp, the model's check for 8 queries a key, then the layout. L.

KSR11 step 5 moves the three R9700 Qwen4 rows to libr4d-exp. The same PR adds that library to qwen4-r9700-iq4r-bf16i8, or the layout stops starting.

## Detailed Solution & Technical Design

### Rules, each kept by a test

| Rule | How it is kept |
|---|---|
| Production is what the owner named | `[production]` in the index lists the names, each with the date of the order. The test fails when that list and the YAML files directly in `configs/` differ, so a layout cannot reach production by being put in the wrong folder |
| Test layouts never ship | The packed list equals the production list |
| Only test layouts may name an experimental library | The test reads `experimental = true` from component.toml |
| A name exists once across both folders | `--configs` takes the first match, so a duplicate could start the wrong layout |
| A production variant has a production parent | The release must hold both files |
| A variant says what it changes | The existing `variant-of` and `differs` test also covers the test folder |
| A format test never shortens sessions | A test variant that changes `kv-cache-dtype` may not list `max-num-seqs`, `max-model-len` or `kv-cache-tokens` in `differs` |
| Moving a layout out of production loses no check | The kernel checks (`built_rows.py`, library lists, kernel order) read both folders |

Until the owner names the set, `[production]` holds today's files, marked `order = "pending"`.

Kernels do not follow a layout out of production. A proven kernel stays in the shipped libraries as long as any layout uses it, production or test (KERNEL_LIBRARIES.md rule 8). So most test layouts start with a normal release; only those with an experimental library need KSR11's test home.

### Finding a layout again

With many test layouts, the owner needs one place that says what each is for and where it stands. `candidates/index.toml` holds only what the YAML cannot say:

```toml
[test.qwen4-r9700-iq4r-bf16i8]
question = "Is 16/8 as fast as 8/8 with a full-length cache?"
plan = "RSC50"
state = "new"          # new, starts, eligible, rejected
checked = ""           # release or build of the last start, and the date
evidence = ""          # the evidence folder
```

The rest comes from the YAML: model, cards, cache format, parent and differences. `bigcherry layout list` prints both together, grouped by model, production first. The table in `candidates/README.md` is written by the same code, and a test fails when it is stale or a layout has no entry.

`eligible` means that every bar is met. It changes nothing else: the lead shows the owner the figures and waits for an order.

**Names** follow the pattern in use: model, engine cards, weights, then what differs from the parent, for example `qwen4-tp2-xtx-iq8r` and `qwen4-tp2-xtx-iq8r-bf16i8`. A test variant's name starts with its parent's name. Existing names stay.

### Starting by name from a checkout

`bc-serve start NAME --configs engines/radiance/configs/candidates` finds the file by name today. Two things make it inconvenient, and one makes it fail:

- **Expert heat files fail.** `@bundle/heat/NAME` is looked up in a `heat` folder beside `configs`. A release has it; a checkout keeps the files in tools/lab/radiance/heat. Every Flash-Next layout with helpers names one.
- The lease, model folder, run folder and port have to be typed each time.
- bc-model starts only what its release ships.

`bigcherry layout start NAME [--port N] [--home DIR]` removes these. It is a new subcommand of the existing `bigcherry layout`, which only inspects today, and needs no change to bc-serve:

1. Find NAME in either folder. Unknown: print the closest names.
2. Read the layout's libraries. If one is experimental, `--home` must be a test home that holds it; otherwise stop and name the library. Without `--home`, use the installed release.
3. Write a copy for the run with arm_yaml.py, which already spells out the heat path and can set the port. The default port is a free one from 18400 to 18419.
4. Start it with `--native-config` as the command of the gpu lease. If a model is running, say which and stop; never stop another one.
5. Print the address, the log and the stop command.

`status` and `stop` pass the run folder to bc-serve. Measured plans go to their own folder under the work root, apart from bc-model's and Gate E's.

This stays a checkout command. Teaching bc-model about checkouts would put test files into the image's production tool.

### Gate E covers production only

Gate E has a fixed list of six names, two of them also fixed in its result line. Step 3 replaces the list with every YAML in the bundle, and prints one line of figures a layout. The gate then follows the production set without an edit. This lands with the move and not before, since the bundle holds about 20 layouts today and each start takes minutes.

Test layouts are then not started at each release. `checked` in the index shows how old the last start is.

### The move, once the set is named

One `git mv` a layout, plus what refers to it:

- `variant-of`: a production layout whose parent moves becomes a layout of its own, without `variant-of` and `differs`.
- Heat files: the release packs only those that production layouts name. This follows by itself.
- `recommended: true`, used by `bc-serve init`, may stand only in production.
- C++ fixtures and tests that name a moved layout, and the pages and pictures in docs/reference: update links and mark the page as a test layout.
- Saved bc-model launches. On this host they use flashnext-4gpu, glimmer15-tp2-xtx-iq8r, qwen27b-tp3-long-q8 and qwen27b-tp3-q8. A saved launch whose layout leaves the release stops working, so the owner's list should cover these or accept that. #3632 already removes qwen27b-tp3-q8.
- The four files in tools/lab/radiance/layouts are test layouts too. They move into the test folder, so that there is one.

Two Qwen4 helper layouts in #3632 are new, so by the rule they belong in the test folder.

### Memory

16/8 takes about 1.5 times the memory of 8/8, and sessions keep their full length. The rest has to come from the experts, which then move to host memory or a helper.

For qwen4-r9700-iq4r the measured size is 17,098 bytes a token against 11,482. A cache of 1,048,576 tokens is then 16.7 GiB against 11.2, so about 5.5 GiB more experts leave the card. It may start and be slower; the run decides.

If a start is refused, record the shortfall and do not add the file.

### Eligible for production

A test layout becomes `eligible` when:

1. The rows it uses pass KSR11's bar and are in a shipped library.
2. It passes RSC46's acceptance for quality, retrieval, speed and capacity against its parent.
3. Resumed replies equal cold ones: the same conversation answered from a cached prefix and from an empty cache gives the same greedy text, and token scores within the spread of two cold runs. Cover a resume from VRAM and, where the layout has it, from RAM.

For KL the bar is a mean of at most 0.003, except where the model cannot be judged that way. NemoChonk needs NCK25's paired test, and Flash-Next and Qwen4 need the recorded expert route replayed.

On the owner's order one PR moves the file, never copies it, and adds the name to `[production]`. If the owner wants the format in an existing production layout instead, the PR edits that layout and deletes the test file. Changing the cache format of a production layout needs the order too.

A rejected layout keeps its file and its entry with the reason, until the owner agrees to delete it.

## Code Samples & Guidance

```text
PROD = configs/*.yaml          TEST = configs/candidates/*.yaml
INDEX = candidates/index.toml
EXP = {c.name for c in components if c.experimental}      # empty until KSR11 step 1

test production:  names(PROD) == names(INDEX.production) == packed layouts
test names:       names(PROD) & names(TEST) == {}
test index:       names(TEST) == names(INDEX.test); the plan item exists; state is one of four
                  state eligible or rejected has evidence; README table == render(INDEX, TEST)
test libraries:   for f in PROD + examples:  kernels(f) & EXP == {}
test variants:    for f in PROD + TEST with variant-of:
                      base = the file of that name; fail if none
                      changed_paths(f, base) == differs(f)
                      f in PROD: base in PROD
                      f in TEST changing kv-cache-dtype:
                          differs(f) has no max-num-seqs, max-model-len, kv-cache-tokens

layout start NAME:
    f = find(NAME) or fail(closest names)
    need = kernels(f) & EXP
    fail if need and not home_has(home, need)
    fail if the gpu lease is held: print the holder
    copy = arm_yaml(f, port, heat = checkout heat folder)
    agent-lease acquire gpu -- bc-serve serve NAME --native-config copy ...
```

Each test gets one mutation that must fail: a file added to `configs/` without an order, a duplicate name, an experimental library in a production layout, a changed session count, a stale table.

## Files

- engines/radiance/configs/candidates: index.toml, README.md and the new layouts
- engines/radiance/configs/README.md: the rule and a pointer to the folder
- tools/bigcherry/cli/layout_cmds.py: `list` with both folders and the index, start, status, stop, and the README table
- tools/bigcherry/engine_adapters/radiance_layout.py: `layout_sources` reads both folders, so `show` and `env` also find test layouts
- tools/tests/release/test_native_profiles.py: production list, names, variants, sessions
- tools/tests/release/test_shipped_configs_list_every_library_for_their_card.py, test_kernel_list_order.py, test_libr4d_bc_iqr_kernel_order.py, built_rows.py: read both folders
- tools/lab/radiance/gate-e.sh: layouts from the bundle (step 3)
- tools/lab/radiance/layouts: moves into the test folder (step 3)

## Validation

Smallest disproving test first, without a card: declare each new layout with the build it will use. Every attention and cache-store step on every rank names a GPU kernel, and everything else is chosen as in the parent. If a kernel is missing, the file is not added.

Start command, with bc-serve and agent-lease replaced by stubs: a Flash-Next layout gets a heat path that exists; a layout with an experimental library and no home is refused before the lease is taken; a held lease is reported and nothing is stopped. Then one real start by name.

Per new layout:

1. One start under the gpu lease with 8 sessions and the parent's cache size. Record tokens held, experts in host memory and the kernels issued.
2. A short greedy reply, once cold and once resumed.

Step 3: pack a release and list it. It holds the production set and no other layout, and no experimental library. Gate E started exactly those layouts. Every moved layout declares the same kernels as before the move.

Stop rules: a layout starts only with fewer or shorter sessions; a production layout selects another kernel; a release contains a test layout.

## Effort & Risk

Steps 1 to 4 are small to medium and need little card time. Steps 6 and 7 are kernel work that RSC46 and GLM09 already hold.

Risks:
- Test layouts are not started at each release, so one can break unnoticed. The offline kernel checks still cover them, and the index shows the last start.
- Qwen4 on the R9700 may lose decode speed with 5.5 GiB more experts in host memory. That is a result to report.
- Many layouts are never decided. The list shows each one's question, state and age.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 8, 9 and 11
- engines/radiance/configs/README.md: whole-file variants, no `--set`
- No engine setting, model name or hand-picked constant is added
- Sessions are not shortened to make a layout fit

## Acceptance Criteria

- The rules in the table are tests, and each fails on its mutation.
- Any test layout that needs no experimental library starts from a checkout with `bigcherry layout start NAME` alone.
- `bigcherry layout list` shows every layout with its purpose, state and last start.
- A release contains exactly the layouts the owner named, and Gate E starts exactly those.
- Each row of the 16/8 table has a layout that started, or a recorded reason with the missing rows or memory.
- No layout entered or left production, and no production layout changed format, without the owner's order.

## Notes

2026-12-24 (AEDT): created on the owner's direction. Kernels: KSR11. State of 16/8 per model and the acceptance figures: RSC46.

Open for the owner: whether any layout in the last table should move out of the release.

2026-12-24 (AEDT): created on the owner's direction, and revised the same day after the owner's rule that production is a small set only the owner adds to. Kernels: KSR11. State of 16/8 per model and the acceptance figures: RSC46.

Open: the owner's list of production layouts. Step 3 waits for it.

## Change Log

- 2026-12-23T22:48:21.825364+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:49:04.050548+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-23T22:52:46.555031+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
