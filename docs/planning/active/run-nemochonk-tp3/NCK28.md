---
id: NCK28
order: 33
plan: run-nemochonk-tp3
state: pending
created-at: '2026-12-30T04:08:37.378902+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P3
---

# NemoChonk Flash 422B: which layout, and is it worth it

## Description

Asked for by the owner on 30 December 2026: a detailed plan for NemoChonk Flash 422B with layouts to choose from. **Plan only: no build, no download, no card run until the owner chooses.**

The model is Mistral's larger NemoChonk: 422 billion weights, 24 billion used for each token, text and images, up to 1M tokens. Its files are about 162 to 177 GiB, more than twice the memory of all our cards together. So a large part of the experts stays in RAM and is copied to a card when needed. That copying decides the speed.

**In short**

- It should run here. My estimate for the best layout is 40 to 75 tok/s with one client. Published: 50 to 73 tok/s on two R9700 cards at full PCIe width.
- Recommended layout: **A, both XTX and the R9700**. It needs the most work of the realistic ones, but on patches we already have.
- Start with **E, the two XTX alone**, as a test. With an unpruned file it should need no new engine code. It answers the first question, whether the answers are better than those of Flash-Next, before anything is built.

## Steps

1. [x] Public facts, sizes and our support, from public pages and source (30 December). Below.
2. [ ] **Owner:** choose a layout, and allow one download of about 162 to 177 GiB.
3. [ ] **Card-free check** of the file and layout E on the current release: does the plan fit, are all kernels found, how much RAM is left?
4. [ ] **Answer quality first**, on layout E, slow is fine: the owner's kind of tasks against Flash-Next, same prompts, same effort level, blind comparison. Not better: stop and delete the file.
5. [ ] **Which experts are used**, from the same starts. Replay the counts for layouts A to C. This replaces the widest guess below. Stop if the replay gives less than 40 tok/s for every layout.
6. [ ] Build what layout A lacks (see "What is missing"), each part with its test, off by default.
7. [ ] Run A: known answers, KL against layout E, speed with 1, 4 and 8 clients, cold prompts of 2K and 32K, a long conversation.
8. [ ] Try the RX 6900 XT as expert helper (layout B) only if step 5 predicts a gain.
9. [ ] One recommendation to the owner: production, test layout, or drop.

## Detailed Solution & Technical Design

### Facts

Read on 30 December from the model pages, their configuration files and the source of Radiance 2.14.0. Speeds and quality figures are the publishers' own; none is checked by us.

| | |
|---|---|
| Structure | 92 sublayers: 40 linear-attention, 12 sparse-attention, 4 dense, 36 expert layers. One drafter layer with experts of its own. 512 experts a layer, 10 used for each token |
| Width | 5,632; experts work on 1,536 and are up to 7,168 wide |
| Licence | Mistral's modified MIT licence. A separate agreement is needed when model access is sold as a service or above 1 billion US dollars a year. Conversions carry the same licence |
| Our release | Upstream 2.14.0 accepts this model's settings in source and ships a 3-bit recipe. Its document still says they are refused. No start was made here |

**Files that exist**

| File | Size | Loads on 2.14.0 | Quality, by the publisher |
|---|---:|---|---|
| [Pruned, 3 and 4 bit, v2](https://huggingface.co/Pearcenator/NemoChonk-Flash-422B-Pruned-IQ3R-4R-3.60bpw-Radiance) | 161.6 GiB | No: needs a width of its own for each expert layer | KL 0.0114 against the original, best token the same in 96.6 % |
| [Pruned, 3 bit](https://huggingface.co/gostar77/NemoChonk-Flash-422B-IQ3R-Pruned-RAD) | 160.5 GiB | No, same reason | KL 0.0146 against a partly quantised reference |
| [Unpruned, 3 bit, with a small drafter head](https://huggingface.co/cypher0n3/NemoChonk-Flash-422B-IQ3R-RAD-DraftHead) | 176.7 GiB | Expected: made with 2.12.0 and tested there on four R9700 | Not measured; 155 of 164 on a coding test |
| [Unpruned, 2 and 3 bit](https://huggingface.co/frank8465/Nemochonk-Flash-422B-A24B-u2u3exps-tp2-Radiance) | 167.4 GiB | Expected: made with 2.12.0 for two cards | KL 0.0151 on a very small sample |

The file on the card the owner showed is 160.8 GiB. The second row is the closest public one; I could not prove that it is the same.

**Published speeds**

| Cards | One client | Four | Source |
|---|---:|---:|---|
| Four R9700, PCIe 4.0 x16 | 148 tok/s | 279 | page of the first file |
| Two R9700, PCIe 4.0 x16, 192 GiB of RAM | 50 tok/s | | older page of the same author |
| Two R9700, PCIe 4.0 x16, 176 GB of RAM | 73 tok/s | 97 | the card the owner showed |

### The layouts

Sizes are for the 161.6 GiB file: 135.7 GiB of experts, 5.6 GiB of drafter experts, 14.6 GiB for the rest of the text model, 5.8 GiB for the image tower and token table, which stay in RAM. The cache is counted at 4.5 GiB, about 400,000 to 500,000 tokens depending on its format.

| | A | B | C | D | E |
|---|---|---|---|---|---|
| Cards | XTX, XTX, R9700 | A and the RX 6900 XT | XTX, XTX; R9700 and 6900 XT help | R9700; the other three help | XTX, XTX |
| Model split | in three, uneven | as A | in two | one card | in two |
| Rest of the model | 6 + 6 + 2.6 GiB | as A | 7.3 on each XTX | all on the R9700 | 7.3 on each |
| Cache | R9700 | R9700 | both XTX, about 260,000 tokens | R9700 | both XTX, about 260,000 tokens |
| Drafter | on the three cards | as A | on the XTX | R9700 | on both |
| Experts on cards | 44 GiB, 32 % | 58 GiB, 43 % | 59 GiB, 44 % | 62 GiB, 45 % | 15 GiB, 11 % |
| RAM for the model | 98 GiB | 84 GiB | 82 GiB | 80 GiB | 126 GiB (141 unpruned) |
| Copied from RAM a step | 0.6 to 1.3 GiB | 0.4 to 1.1 | 0.4 to 1.1 | 0.4 to 1.0 | 1.0 to 1.7 |
| Time for that | 18 to 49 ms | 13 to 42 | 16 to 51 | 59 to 195 | 39 to 80 |
| **One client, estimate** | **40 to 76 tok/s** | 38 to 78 | 34 to 70 | 12 to 31 | 29 to 52 |
| New work | medium | large | large | large | none with an unpruned file, small for a pruned one |
| Main risk | uneven waiting between cards; kernels tied to Nano | helper slower than it saves, as on Nano | the same, twice | R9700 link at x4 | little RAM left, slow |

Disk: 162 to 177 GiB for every layout. The model drive has 1.1 TB free. A start reads the file at about 2.8 GB/s, so loading takes about a minute.

**How the estimate was made.** Drafts accepted as published give about 3.1 tokens a step. On two R9700 cards about 15 % of the experts fit. The card the owner showed states 0.4 to 0.5 GiB copied a step, taken here as one card's share, so about 0.9 GiB together. The slower published speed implies about 1.6 GiB. For our layouts that amount falls with the share of experts on cards: in proportion at worst, with its square at best. Link rates are our measured ones: 12.4 GiB/s for an XTX, 6.3 for the R9700, 3.3 for the 6900 XT. Other work in a step is taken as 20 to 40 ms and a helper's hand-over as 4 to 12 ms. These two are guesses from the published runs and our Nano measurements. A second effect is not in the numbers: while the first XTX reads RAM, the other cards can lose up to half their rate.

### Recommendation

**A, reached through E.** A spreads the copying over three links and the work over the three fast cards, keeps the cache in one place, and is the shape of our Nano layout. E comes first since it costs a download and a start, not a build.

- B can follow A. On Nano the 6900 XT made every layout slower, but there all experts fitted without it. Here it would save copying.
- C and D need the helper to compute this model's 3-bit experts, which it cannot do today. D is also limited by the R9700's x4 link.
- E stays a test layout. It leaves about 24 GiB of RAM for old conversations with the pruned file and about 9 with the unpruned one.

### What is missing

| Part | XTX | R9700 | 6900 XT |
|---|---|---|---|
| 3- and 4-bit experts | upstream kernel, present | upstream, present | upstream, present, lowest speed class |
| Linear attention | present, fits this model's sizes | present | none; not needed for a helper |
| Sparse attention, BF16 and FP8 cache | present | present | not needed |
| BF16 keys with INT8 values | none | ours, fixed at 16 query heads; this model has 32 | not needed |
| Split over three cards | ours, checks for Nano's 16 heads | the same | not needed |
| Different expert width for each layer | not in 2.14.0 | not in 2.14.0 | not needed |
| Expert helper for this model's experts | none: our worker knows Nano's 4-bit form, not the 3-bit one with this activation | the same | the same |

"Present" means the source accepts the sizes. None of these kernels was run with this model's shapes, and their speed on the XTX is unknown.

Work for A, in this order. I add no dates:

1. **Width for each expert layer** (small to medium). The model reader and the plugin take the width from each layer. A public Apache-2.0 version exists in a community fork; use it as a reference, credit it, and keep ours small. Only for the pruned files.
2. **Three-card split for this model** (medium). Take head counts and widths from the model instead of Nano's numbers in rad0126 and rad0127. Choose the shares so that every group stays whole.
3. **Cold experts by link speed** (medium). Whole experts belong to one card, so the R9700 should own fewer of the rarely used ones. Derive it from measured link rates and use counts, with no fixed numbers.
4. **BF16 keys with INT8 values** (small, later). FP8 is the published choice and enough for a first run.
5. **Kernel speed on the XTX** (open). Only where a profile shows it.

## Code Samples & Guidance

Layout E as a sketch, for `explain` first. Values follow the published two-card file; none is tested here.

```yaml
cards: [0, 1]
models:
  nemochonk-flash:
    tp: 2
    tp-wire: exact
    p2p: "off"
    placement: expert_tiered
    vision-tower-placement: ram
    embedding-placement: ram
    kv-cache-dtype: fp8
    max-num-seqs: 1
    max-num-batched-tokens: 2048
    num-speculative-tokens: 3
```

Keep the state snapshots at F32: the publisher reports drift in long conversations with BF16.

## Files

- `layouts/radiance/test/`: one new file for each tried layout
- `engines/radiance/patches/rad0126_nck06_nemochonk`, `rad0127_nck04_sparse_i8`, and one new package for the expert widths
- `engines/radiance/components/moe-remote`: only for layouts B to D

## Validation

- Step 3: `bc-serve explain` with all cards hidden; every operation has a kernel; RAM left is stated.
- Step 4: 30 to 40 tasks from coding, planning, tool use and long documents. Each answer is judged without knowing the model. Record both effort levels and the time to a finished answer.
- Step 6: device tests of each changed kernel path against the reference; the Nano layout gives the same output as before.
- Step 7: known answers, KL against layout E on the same file, no fault in 30 minutes of mixed load.

**Go or stop**

| Question | Go | Stop |
|---|---|---|
| Better answers than Flash-Next? | clearly, on the owner's tasks | level or worse: drop the model, delete the file |
| Predicted speed after step 5 | 40 tok/s or more with one client | below 40 for every layout |
| Measured speed of A | 40 tok/s or more, and a finished answer is not slower than the gain in quality is worth to the owner | below 40 after one round of tuning |
| Prompt speed | 1,000 tok/s or more at 32K | below: long documents take over half a minute |

The two speed floors are proposals. The owner can move them.

## Effort & Risk

Large if it goes to production; small up to step 5. The widest risk is the copying from RAM: the amounts come from other people's runs. The model also uses most of the machine, so it can only take turns with the other production models, and each switch costs about a minute.

## Standards



## Acceptance Criteria

- [ ] The owner has chosen a layout or dropped the model.
- [ ] The comparison of answers with Flash-Next is recorded before any engine work.
- [ ] The chosen layout has a measured speed, a quality check and a recommendation, or the item records where it stopped and why.

## Notes

Two ideas from the same card hold for our present models too and have items of their own: a short drafter vocabulary ([NCK29](NCK29.md)) and tuning of small decode kernels ([ENG28](../tuning-radiance-engine/ENG28.md)). Drafting from text already seen is in [ENG27](../tuning-radiance-engine/ENG27.md).

## Change Log

- 2026-12-30T04:08:37.378902+00:00 (created-by): Created by bigcherry-3
