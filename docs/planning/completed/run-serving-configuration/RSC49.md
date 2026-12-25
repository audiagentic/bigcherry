---
id: RSC49
order: 0
plan: run-serving-configuration
state: superseded
created-at: '2026-12-23T22:27:52.988224+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Every proven serving feature on every layout: coverage, ranked gaps and what is missing in code

## Description

Owner question, 2026-12-24: do 16/8, pipelined prefill and our other proven features work on all models? No. This item says where each one stands, ranks what is missing, and hands each gap to the item that owns it or designs it here.

Method: the setting from the shipped config, support from the 2.12.1 source as we build it, and effect from the logs of starts made between 20 and 24 December ([evidence](../../../evidence/2026-12-24-enhancement-coverage/README.md)). No cards were used.

### Summary

| Feature | Works and is on | Off, no code needed | Code missing | Does not apply |
|---|---|---|---|---|
| 16/8 cache | 27B (4 of 5), Glimmer two cards, flashnext-4gpu-bf16i8 | Flash-Next with the R9700 as engine, Qwen4 on the R9700 (memory and quality decide) | Qwen4 and Flash-Next on two XTX, Glimmer three cards; NemoChonk: kernels under test | - |
| Pipelined prefill | 27B (all), Glimmer (both) | - | NemoChonk; Qwen4 and Flash-Next on two XTX | Any layout with one engine card: there is no exchange to overlap |
| RAM cache | 27B (4 of 5), Glimmer, Flash-Next (all but one) | Qwen4 (all three), NemoChonk, flashnext-r9700; off on purpose on the bf16 27B layout | - | - |
| Prefix resume and snapshots | All | - | - | - |
| Resume at the nearest snapshot | 27B, Flash-Next, Qwen4 | Glimmer, NemoChonk | - | - |
| Drafter state kept in the snapshot | 27B, Glimmer | Qwen4 (all three) | - | Serial draft heads |
| Drafting | All | - | - | - |
| Adaptive draft depth | Qwen4 on the R9700, NemoChonk | 27B, Glimmer, Flash-Next, Qwen4 on two XTX | - | - |
| Block verification of drafts | Glimmer, NemoChonk | 27B, Qwen4, Flash-Next | - | - |
| Prefill interleave | All but three; tuned to `auto:1` or 2 on Glimmer, NemoChonk and two 27B layouts | flashnext-4gpu, -4gpu-bf16i8 and -2xtx-rdna2-tail-combine set it to 0 | - | - |
| Expert placement by use | Flash-Next | - | - | Dense models (27B, Glimmer); Qwen4 and NemoChonk while all experts fit on the cards |
| Helper cards | Flash-Next (9 of 10 layouts) | Qwen4, NemoChonk: they run, but were slower | - | Dense models |

### Per layout

A mark after a setting tells how it is known. **R**: seen acting in a run of this layout. **S**: set and accepted at a start, effect not shown on this layout. **C**: from the code. "No" means that code is missing.

| Layout | 16/8 | Pipelined prefill | RAM cache | Resume; snapshots | Drafting | Interleave | Placement by use | Helpers |
|---|---|---|---|---|---|---|---|---|
| flashnext-4gpu | off, 8/8 (C: rows exist) | n/a | on S | nearest; 72 S | MTP 3 fixed R | 0 | on R | on R |
| flashnext-4gpu-bf16i8 | on R | n/a | on S | nearest; 72 S | MTP 3 fixed R | 0 | on R | on R |
| flashnext-2xtx, -2xtx-combine, -2xtx-rdna2-head, -2xtx-rdna2-tail | off, 8/8 (C: rows exist) | n/a | on S | nearest; 72 S | MTP 3 fixed R | 0.25 S | on R | on R |
| flashnext-2xtx-rdna2-tail-combine | off, 8/8 (C: rows exist) | n/a | on S | nearest; 72 S | MTP 3 fixed R | 0 | on R | on R |
| flashnext-r9700 | off, 8/8 (C: rows exist) | n/a | off | nearest; 72 S | MTP 3 fixed R | one session | on R | none |
| flashnext-tp2xtx, -tp2xtx-r9700 | no: XTX rows | no C | on S | nearest; 72 and 42 S | MTP 3 fixed R | 0.25 S | on R | on R |
| qwen4-r9700-iq4r | off, 8/8 (R in a trial) | n/a | off | nearest; 44 R | DFlash2 7 adaptive R | 0.25 S | all fit | none |
| qwen4-tp2-xtx-iq4r | no: XTX rows | no C | off | nearest; 96 R | DFlash2 3 fixed R | 0.25 S | no moves seen | none |
| qwen4-tp2-xtx-iq8r | no: XTX rows | no C | off | nearest; 40 R | DFlash2 3 fixed R | 0.25 S | all fit | tried, slower |
| glimmer15-tp2-xtx-iq8r | on R | on R | on S | exact; 96 R | DFlash2 7 fixed, block R | auto:1 R | n/a | n/a |
| glimmer15-tp3-iq8r | no: rows on both card types | on R | on S | exact; 96 S | DFlash2 7 fixed, block R | auto:1 R | n/a | n/a |
| nemochonk-tp3-xtx | kernels under test (NCK25) | no C | off (R in a trial) | exact; 48 R | MTP 3 adaptive, block R | auto:1 S | all fit | tried, slower |
| qwen27b-2xtx | on R | on R | on S | nearest; 72 S | DFlash2 3 fixed R | 0.25 S | n/a | n/a |
| qwen27b-tp3-q8 | on R | on R | on S | nearest; 24 S | DFlash2 7, 3 from two sessions R | 0.25 S | n/a | n/a |
| qwen27b-tp3-q8-capacity | on R | on R | on S | nearest; 72 S | DFlash2 3 fixed R | 0.25 S | n/a | n/a |
| qwen27b-tp3-long-q8 | on R | on R | on R (release 2090.2) | nearest; 72 R (same) | DFlash2 7, 3 from two sessions R | 2 S | n/a | n/a |
| qwen27b-tp3-long-q8-bf16 | bf16 on purpose | on R | off on purpose | nearest; 72 S | DFlash2 3 fixed R | 2 S | n/a | n/a |

Settings only the 27B has: the `overlap` cache method and early publish (four layouts), and the prefill governor (the two long layouts). ENG18 decides whether the governor stays. The other two follow RSC44.

### Findings to act on

1. **A RAM cache size is not proof.** On Flash-Next and Glimmer the tier starts, but no run shows a conversation that lost its card memory coming back from RAM. Only the 27B and, in a trial, NemoChonk have that proof. The 27B run dates from release 2090.2.
2. **`pipelined-prefill` is accepted and ignored** by NemoChonk, Qwen4 and Flash-Next. No code in those models reads the setting, so `on` would change and print nothing. The same silence hides other unsupported settings.
3. **Two-card Flash-Next and Qwen4 can never pipeline as the code stands**, not even with wider steps. See Detailed Solution.
4. **Glimmer skips some snapshots.** In 7 of 9 three-card starts and 3 of 5 two-card starts the engine warned that a snapshot had no fresh drafter state and was not saved. The 27B, with the same type of drafter, never warned. Lost snapshots make a return start further back.
5. **Snapshot counts are uneven**: 24 to 96, from session count and length. RSC44 step 2 (`resumable`) replaces this by a size that follows the cache.

## Steps

Ranked by expected gain for the work. Owners are proposals; the lead assigns.

| # | Gap | Expected gain | Work | Owner |
|---|---|---|---|---|
| 1 | RAM cache on for NemoChonk and Qwen4, with `resumable` snapshots | A returning 35K conversation on NemoChonk: 13.5 s to 0.3-1.1 s | S each, settings and one run | bigcherry-2 (NemoChonk assigned) |
| 2 | Qwen4: keep the drafter state in the snapshot | No re-reading of up to 2,048 tokens for the drafter after each return | S, settings, in the PR of step 1 | bigcherry-2 |
| 3 | Prove returns from RAM on Flash-Next and Glimmer; find why Glimmer skips snapshots | Confirms a feature we already count on | S | bigcherry-4 |
| 4 | Drafting: block verification, then adaptive depth, on 27B, Qwen4 two cards, Flash-Next | Glimmer gained 5 to 9 % tok/s at temperature 1 from block verification; Qwen4 on the R9700 went from 404 to 444 tok/s at four sessions with adaptive depth and its lookup table in RAM | S a model, settings | codex-rum64-212, under ENG22 |
| 5 | Interleave on the three Flash-Next layouts that set 0 | Shorter pauses in running replies while a prompt is read. Costs a later first token | S, settings | codex-rum64-212, with RUM66 step 1 |
| 6 | Pipelined prefill on NemoChonk | 32K prompt: 7.4 s to 4.5-5.2 s by the model in NCK24 | L, code | codex-nck13, NCK24 steps 3 and 4 |
| 7 | 16/8 on Qwen4 and Flash-Next with two XTX, Glimmer three cards | Owner's default cache format. Uses about 1.5 times the memory of 8/8 | M, kernel rows | as in RSC46, GLM09, NCK25 |
| 8 | Pipelined prefill on Qwen4 and Flash-Next with two XTX | Unknown. Glimmer's two-card 32K prompt rate rose 43 % | M, code | bigcherry-3 designs, codex-rum64-212 builds, only if the bound below passes |
| 9 | Resume at the nearest snapshot on Glimmer and NemoChonk | Up to 2,048 fewer tokens to re-read a return. The reply may differ in rounding from a cold run | S, settings | owner's choice, then bigcherry-2 |

No work: helpers on Qwen4 and NemoChonk (measured slower), live moves between cards on Flash-Next (RUM57 owns it), placement by use on NemoChonk (measured, no clear gain).

1. Steps 1 to 5 of the table. Each is one small PR a model with its own run.
2. Report what really runs: see Detailed Solution. Proposed owner bigcherry-4.
3. Bound for row 8, then its design is confirmed or dropped.
4. Refresh both tables from the report of step 2 and close this item when each row is done or has its own item.

## Detailed Solution & Technical Design

### Row 1 and 2: RAM cache on Qwen4

No engine change. In the three Qwen4 configs: `memory.host-kv-mib: auto` in place of 0, the calibration value `resumable` for `checkpoint_share`, and `checkpoint-draft-window: true`.

- The conversation cache competes with the experts kept in RAM. On these layouts all experts fit on the cards today, so their RAM copies matter only at load. If #3632 ships longer sessions that move experts to RAM, size the two together: experts first, the cache takes what remains.
- Order: NemoChonk first (already assigned), then qwen4-tp2-xtx-iq8r, then the other two.
- Flash-Next has 12 GiB, which holds 904,328 tokens: three conversations of today's longest length, 262,144. With sessions of up to 1,048,576 tokens (#3632) it is less than one. The engine then warns at start and asks for 14,249 MiB.

### Row 3: Glimmer's skipped snapshots

The engine refuses to save a snapshot at a step where no running session had a fresh drafter pass (`engine_draft.cpp`, counter `radiance:draft_window_stale_ckpt_total`). Refusing is right: a stale drafter state must not be saved. First find which steps cause it. Read the counter and the snapshot positions for one 20,000-token prompt alone, the same with a second session decoding, and with drafting off. If the snapshots at a prompt's end are affected, a return loses up to one interval of 2,048 tokens or more, and it needs its own fix item. If only positions inside a reply are affected, record it and leave it.

### Row 8: why two XTX never pipeline Qwen4 and Flash-Next

Both use the same model code (`qwen4exp_fp8`). It has a pipelined step, with three conditions:

1. The step is wider than one checkpoint interval. That needs `prefill-span` above 1, which no config sets.
2. More than one engine card.
3. `ar_exact_write_rows < max_tok`: the blocks do their own exchange at wide steps.

On two cards the exchange is fused into the write of the hidden state for every step size (`ar_exact_write_rows` returns `max_tok`), so condition 3 never holds. The fused form saves work but cannot run beside other computing. The pipelined step was made for three or more cards.

Change, only if the bound passes: on two cards, when pipelining is asked for, declare the fused write only up to the decode and verify rows. Four cards already do this (`ar_wide_write_rows`). Wide prefill steps then use the separate exchange on the second lane. Decode keeps its present path. `auto` stays as today, so nothing changes without the setting.

The step must also be wider than an interval: `max-num-batched-tokens: 4096` with an interval of 2,048 and `prefill-span: 2`. This costs card memory for the larger step, which on Flash-Next comes out of the experts. Record both.

### Report what really runs

`bigcherry feature-report` reads what a config asks for. `feature-states.v1.json` of a run repeats most of it: the RAM cache is reported from its size, drafting from its depth. Neither says whether a feature acted. Extend the report with `--run DIR`, which reads that run's engine and helper logs and counters and gives one of five answers a feature:

| Answer | Meaning |
|---|---|
| acted | Its counter is above 0 or its line is in the log |
| idle | On and supported, but nothing in this run called for it |
| ignored | Set in the config, but this model's code does not read it |
| off | Not set |
| does not apply | One engine card, dense model, all experts on the cards |

`ignored` needs one list: which model code reads which setting. Derive it from the source when the report is built (does the model's folder read the field?), not by hand. The engine should also warn at start when a stated setting is ignored; `pipelined-prefill` is the first case. That is a small change in rad0020, which adds the setting: the model code reports whether it took it, and the engine warns if none did.

## Code Samples & Guidance

```text
# row 8, qwen4exp_fp8 declare, two cards
want = pipelined_prefill == on and world == 2 and prefill_span > 1
fused_rows = decode_and_verify_rows(g) if want else max_tok     # today: always max_tok
declare ar_hc_write, ar_gather_hc_write for M in 1..fused_rows
pipe_on = span_on and world > 1 and fused_rows < max_tok         # existing condition, now reachable
# unchanged: step_pipelined checks every layer issues its own exchange, else the step runs serially

# feature-report --run DIR
for feature in catalogue:
    if not applies(feature, model, layout):      answer = does_not_apply(reason)
    elif not stated_or_default_on(feature):      answer = off
    elif not model_reads(feature, arch_source):  answer = ignored
    elif counter(feature) > 0 or line(feature):  answer = acted(value)
    else:                                        answer = idle
exit 1 if any stated feature is ignored

# counters
ram_cache    entries copied back from host memory, or cached tokens of a request whose blocks had left the card
resume       cached tokens of a request
pipelined    first pipelined step line; add a counter when the line is not enough
adaptive     spread of draft_verify_depth_total over more than one depth
placement    promotions + demotions after warm-up
helpers      requests served by each helper
```

## Files

- engines/radiance/configs/*.yaml (rows 1, 2, 4, 5, 9)
- engines/radiance/patches: rad0020 (warning for an ignored setting); a new patch for row 8 if its bound passes
- tools/bigcherry: feature report (`--run`)
- docs/evidence/2026-12-24-enhancement-coverage
- Owned elsewhere: RSC44 (cache), RSC46 and GLM09 and NCK25 (16/8), ENG22 (drafting), NCK24 (NemoChonk pipeline), RUM57 (live moves), RUM66 (interleave), ENG18 (governor)

## Validation

Smallest test that could disprove each row, before any larger work:

- Row 1: one start a model. Send a 35K conversation, push it off the card with others, send it again. Pass: tokens came back from RAM (counter), first token at least five times sooner than cold, same reply as a run without eviction, decode ms a step within the repeat spread.
- Row 2: the same start. The drafter refill count stays 0 after a return.
- Row 3: the row 1 test on flashnext-4gpu and glimmer15-tp3-iq8r, no config change.
- Rows 4 and 5: ENG22's and RUM66's own rules. No load may get slower.
- Row 8, bound first, no code: profile one cold 32K prompt on qwen4-tp2-xtx-iq8r and flashnext-tp2xtx and take the exchange and compute time of a step. With perfect overlap a step takes the larger of the two. Drop the row if that saves less than 10 % of prompt time after the cost of giving up the fused write.
- Report: run it on the logs behind this item's table. It must give the same answers, and `ignored` for `pipelined-prefill` on NemoChonk. A test per answer with small fixture logs.

## Effort & Risk

Rows 1 to 5 are settings with one card run each. Rows 6 to 8 are code. Risks:

- RAM: several models with a RAM cache on one host. Each start sizes it from the room that is there (RSC45), so a second model gets less.
- Block verification on Flash-Next and Qwen4 needs a draft head those model packs may lack; the start then refuses, and the row ends there.
- Adaptive drafting changes rounding between runs, even at temperature 0. ENG22 covers it.
- The per-layout table goes stale with every config change. That is why the report comes before a refresh by hand.

## Standards



## Acceptance Criteria

Each cell of the summary is one of: shown acting in a run on a current release, does not apply, measured and rejected with its figure, or owned by a named open item. A stated setting that a model ignores gives a warning at start. The tables can be made again with one command.

## Notes

2026-12-24 (AEDT): the public feature page (RUM72) takes its proof column from the report of step 2. The report therefore also writes one record for each feature and model: answer, release, run and evidence link. The two tables of this item are then replaced by that page, not refreshed by hand.

2026-12-25, superseded. RSC59 holds the coverage table and the trials (row 1 here was its trial 1, done, #3771). RSC55 holds the report of what really runs (step 2 here).

## Change Log

- 2026-12-23T22:27:52.988224+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T22:28:51.943321+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-24T00:12:31.943947+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:10.350886+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.518035+00:00 (state-transition): State: pending → superseded
