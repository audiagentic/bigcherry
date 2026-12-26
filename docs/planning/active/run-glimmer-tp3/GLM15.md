---
id: GLM15
order: 0
plan: run-glimmer-tp3
state: in_progress
created-at: '2026-12-23T22:59:13.722499+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Glimmer: finish the 16/8 cache on two cards, start it on three

## Description

The owner put Glimmer next on 26 December 2026: features and speed, no layout tuning.

The production layout runs on two XTX with the 16/8 cache. A start log of 2130.1.0 shows that it lost four things int8 has: one launch for norm, rotary and cache write, chained attention launches, the split of long prompt steps, and native attention code. Three cards cannot use 16/8 at all. The first steps close both gaps with one set of rows.

Gate E on 2130.1.0:

| | Two XTX, 16/8 | Two XTX and R9700, 8/8 |
|---|---:|---:|
| One client, real prompts, tok/s | 117 | 127 |
| Eight clients, real prompts, tok/s | 370 | 326 |
| Prefill of about 1,000 tokens, tok/s | 2,717 | 2,279 |
| Shared cache, tokens | 1,567,472 | 3,695,424 |

## Steps

Design of steps 1 to 3: [native rows for two and three cards](../../../design/glimmer-tp3-packed-kv.md). Design and review: bigcherry-3. Card checks: bigcherry-4.

1. [ ] **One launch for norm, rotary and cache write at 16/8, and chained attention rows.** Production on two cards. bigcherry-2. M.
2. [ ] **Native 16/8 attention rows for 16 queries a cache head on the XTX**, with the split of long prompt steps. Three shim rows leave. Production on two cards; also GLM11's largest item for this model. codex-rum64-212. M.
3. [ ] **16/8 on three cards:** the same rows for 8 queries, the R9700's rows from its own source, the plugin's check, a test layout. codex-rum64-212. M.
4. [ ] **Report step time and tokens a step with 8 clients** in Gate E's load; the tool measures both and drops them. bigcherry-4. S, no card.
5. [ ] Remaining shim rows this model uses, in GLM11's order.
6. [ ] Deferred: exchange, finish GLM14's choice of pieces by message size. codex-rum64-212. M.
7. [ ] Deferred: joined exchange and normalisation for three ranks. bigcherry-2. M. A trace of two and three cards comes first and only if this is taken up.

## Detailed Solution & Technical Design

### What Glimmer has and what it lacks

Read from the start log and the plugin of 2.13, and compared with the 27B and Qwen4.

| Feature | Glimmer in production | Do we add it? |
|---|---|---|
| 16/8 cache | yes, two cards | Step 3 for three |
| Drafting with DFlash2, verified as a block | yes | - |
| Prompt steps in two overlapping pieces | yes (GLM10) | - |
| RAM cache; snapshots that carry the drafter's window | yes | - |
| Images, video, tools, thinking levels | yes | - |
| Norm, rotary and store in one launch | only with int8 | **Step 1** |
| Chained launches of the attention rows | only with int8 | **Step 1** |
| Split of long prompt steps by context | only with int8 | **Step 2** |
| Native attention code | int8 prefill and decode only | **Step 2** |
| Tree drafts | no | No, see below: they exclude the drafting we use |
| Joined exchange, normalisation and quantising | two cards; not three | Deferred, step 7 |
| Early sharing of a prompt still being read, resume at the nearest snapshot, prompt governor, short drafts under load | in the engine, not set here | No: settings of a layout, and the layout stays as it is |
| Lending the activation memory | no; the plugin does not offer it | No: it is lent to experts, and this model has none |
| Sharding replicated layers (`shard-trunk`, `shard-attn`) | no | No: feed-forward and attention are already split over the cards |

### Tree drafts: checked without a card, not taken

A tree lets one step check several guesses. Upstream reports 7 % more decode for one user and 6 to 9 % for up to 16 on a Gemma model with the same kind of drafter. In 2.13 a tree and coupled drafting exclude each other: with coupling on, the drafter proposes a chain (`rad_block_dflash2.h`). Production uses coupling, and `draft-verify: block`, which gave 5 to 9 % above temperature 0, needs it. This model samples at temperature 1 unless a request says otherwise. So a tree would give up a measured gain for one measured on another model, and it needs tree rows for the packed cache and changes to the plugin. Take it up again if upstream lets a tree carry coupled draws.

### What is known about three cards

| Finding | Status |
|---|---|
| The R9700 is on PCIe 4.0 x4: 7.0 GB/s measured, against 14.2 GB/s for each XTX. Every exchange goes through host memory and waits for the slowest link | Proven (VTP36) |
| Decode already uses the two-step exchange. rad0024 hands every three-rank message from 32,768 elements to it, and one client already sends 53,248. The R9700 holds no share of the sum, so it sends one message and receives one | Proven in the code and the start log |
| One exchange with all three cards takes 51 µs at 8 rows, 181 µs at 32 and 272 µs at 64 | Measured alone (GLM14) |
| A step has about 105 exchanges, so they take about 5, 19 and 29 ms at 8, 32 and 64 rows | Calculated. GLM14's engine trial supports it at 32 rows: 43 µs less for each exchange predicts 4.6 ms, and the step fell by 4.5 ms |
| Decode cannot overlap an exchange with computing. The pipeline refuses steps with draft rows | Proven in the code |
| Two cards use one joined operation for exchange, normalisation and quantising. Three cards run these separately, because the engine asks for two or four ranks | Proven in the code; its cost is not measured |
| The decode attention kernel is as fast at 16/8 as at int8 | Measured alone (GLM09). It leaves out the four extra launches a layer that steps 1 and 2 remove |
| The cost of an exchange on two cards | Not measured, so the difference between the layouts is not yet attributed |

In GLM14's trial the step grew from 24 to 42 to 63 ms at 1, 4 and 8 clients. By the calculation, exchanges are about 24 of the 39 ms of growth from 1 to 8 clients. That makes them the likely main cause, not the proven one.

**Corrected from the analysis.** It said that decode still uses the one-step exchange, where the R9700 receives two messages, and it proposed the two-step form as new work. That form is already in use. What is left is how well it is overlapped: 852 KB at 7.0 GB/s takes 122 µs, and the exchange takes 272 µs at 64 rows. Better overlap could save at most about 16 ms a step at 64 rows. No schedule reaches that in full.

**Gate E with 8 clients.** With easy prompts, three cards are always slower: 623 to 667 against 714 to 742 tok/s. With real prompts one run varies by about 15%, 324 to 361 against 340 to 399, so single runs do not rank the layouts.

### Steps 6 and 7: the exchange

Below 262,144 elements the exchange runs in one piece. GLM14's private trial used two pieces at decode sizes and gained 4.0, 11.7 and 9.3% at 1, 4 and 8 clients. It is on hold because 3 of 52 greedy replies differed, two of them between the control runs themselves. Next: one boot, distinct prompts, fixed order of arrival, with a control against itself first.

One point needs an answer there. With 8 clients the step fell by 5.5 ms. The separate measurement explains at most 4.6 ms, and only if every exchange had 32 rows. Log the message sizes that occur.

Upstream has exchange, normalisation and quantising as one operation for two and four ranks. Three ranks need a row in libr3d-bc and one in libr4d-bc with the same result bits, and the engine's rank check extended. First read REMOVED_KERNELS.md and upstream's three-rank rows. The trace decides if it is built.

### Not pursued

- **A compressed exchange** (`tp-wire: wht6`). It halves the bytes but changes results. The owner has ruled out lossy speedups.
- **The RX 6900 XT as a fourth card.** It cannot run the engine as a rank, its link has about half the R9700's speed, and a dense model has no experts to hand to a helper.
- **Another slot for the R9700.** This machine has no free one that is wider.
- **Settings and comparisons:** shorter drafts, another feed-forward split, larger prompt steps, a decision run against two cards. Dropped by the owner on 26 December. The figures are in this file's history (#3671) and in GLM10.

## Code Samples & Guidance

In the design document.

```text
step 4, gate_e_load.py:
    _, rate8, ms8, per_step8 = timed(eight requests)
    print name8_ms_step, name8_tok_step beside name8_tps
    # per_step8 counts all clients together
```

## Files

- engines/radiance/components/kernel-shared/packed: generator, rules and launchers
- engines/radiance/components/libr3d-bc and libr4d-bc: row tables, chained lists
- engines/radiance/patches/rad0056_b16i8_kv/patch.py: `b16-muse-groups` and its test
- engines/radiance/engine.toml: every new file of kernel-shared in `repo-inputs`
- layouts/radiance/test: `glimmer15-tp3-iq8r-bf16i8.yaml`
- tools/lab/radiance/gate_e_load.py: step time and tokens a step with 8 clients
- Exchange: as listed in GLM14

## Validation

As the design's section Checks: built-library tests and declared graphs without a card, stored bytes, attention against double precision, the time of one kernel beside the row it replaces, then one start of each layout. For steps 1 and 2 the two-card start is compared with the release, because production changes.

Exchange steps, if taken up: replies unchanged, and no slower than the build before.

## Effort & Risk

Steps 1 to 3 are three PRs. The card time is one kernel window for each PR and one start of each layout.

- The gain of fewer launches is not measured. Step 1's kernel timing gives it before anything is merged.
- Upstream's decode unit is faster at some sizes and slower at others for other rows (GLM11). A row that loses at a step the layout runs is not selected there.
- The R9700's link stays the slowest part on three cards, whatever the cache format.

## Standards

- docs/reference/engines/radiance/KERNEL_LIBRARIES.md
- 16/8, IQ8 and stock power as in the owner's production rule

## Acceptance Criteria

- The two-card layout writes the cache in the fused launch and runs no shim row for attention; answers are right, no fault, and the median step is not slower than the release's.
- Three-card Glimmer starts with `kv-cache-dtype: bf16_i8`, every attention and store step on a GPU row, with right answers and no fault.
- Gate E reports step time and tokens a step with 8 clients.
- Two cards keep the production place; no comparison is planned.

## Notes

2026-12-24 (AEDT): created on the owner's direction. It reopens GLM07's decision to ship both layouts, two cards for several users and three for one.



2026-12-24 (AEDT): a card-free analysis was folded in. Its claims were checked against the code and GLM14's records first. One main claim was wrong (decode already uses the two-step exchange, rad0024) and is corrected above. The owner placed this item after the other model work; the first run, `draft-short-from: 2`, goes in a free card gap.

2026-12-25. One remaining step, ordered by the owner: the 16/8 rows for three cards (step 8, design merged in #3775). Two kernel timings by bigcherry-4 first, then the kernels by bigcherry-2, then the decision run against two cards. The run with shorter drafts goes along in the same card time. Steps 3 to 7 are taken up only if the decision run is lost.

2026-12-26. Cut to features on the owner's decision. This replaces the remaining step of 25 December: no kernel comparison between layouts, no decision run.

2026-12-27. codex-rum64-212 reviewed the plan: order confirmed, details added to the design's checks. By the lead's order, relayed from the owner, Codex takes the complex steps: 2 and 3 move to codex-rum64-212, step 1 stays with bigcherry-2.

2026-12-26, later. Rewritten for the owner's Glimmer focus. New: steps 1 and 2 from a comparison of the start log with int8 and with other models. The design of #3775 is replaced: `libr3d`'s units serve windows too, so the XTX rows need no shim.

2026-12-27 · Step 6. The three-rank exact exchange now accepts ts_pieces_low 1, 2 or 4 below the piece floor. The default stays 1. All 432 rank comparisons were byte equal. With 2 on the Glimmer three-card test layout, control / trial / trial / control on build 870aaa82 gave 3.1%, 3.2–5.2%, 9.9–10.5% and 7.2–7.6% lower ms per step at 1, 2, 4 and 8 clients at matched drafts. The cold prompt medians were 13.59–13.62 s. All answers passed with no faults. The feature was isolated from the attention changes after the run. No shipped layout changed. Measure the other three-rank layouts separately before proposing any pin.

## Change Log

- 2026-12-23T22:59:13.722499+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T23:00:47.018309+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T02:57:33.386068+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk
- 2026-12-24T02:57:33.620491+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:12.544409+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:35.066398+00:00 (state-transition): State: pending → in_progress
- 2026-12-26T20:11:37.464342+00:00 (updated-by): Updated: section:notes
