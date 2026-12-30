---
id: RUM91
order: 9
plan: patching-radiance-upstream
state: in_progress
created-at: '2026-12-29T18:41:47.415041+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: M
priority: P1
---

# Use what Radiance 2.14 already has: unused features, duplicates and consolidation

## Description

The owner, 30 December: "review upstream capabilities and see if we are missing features we can use or should be using or are duplicating or should be consolidating."

Compared: Radiance 2.14.0 (our pin) with its options and guides, our 57 production patches, and the five production layouts. Read from the source, the records and start logs of the current release; nothing was run for this.

**In short**

1. **Images may already be much faster.** 2.14.0 can copy large image weights to free card memory while it reads a picture. Our slow figures for Glimmer and NemoChonk (up to 430 s for a large picture) are from 2.13. Measure again before anything is built (ENG24).
2. **Three layouts keep the image encoder on every card:** 852 to 879 MiB a card on Qwen4, the 27B and Flash-Next. Moving it to RAM gives more cache or keeps more experts on the cards, and makes pictures slower. Step 1 says how much slower.
3. **No production patch is a plain duplicate of 2.14.0.** The last one (rad0114) went with the bump. Three small kernel patches should prove again that they are still faster.
4. **Several patches can be merged into fewer packages.** That saves work at each bump and changes nothing for users.
5. **Four of our fixes would suit upstream.** Offering them is the only way to stop carrying them. The owner decides.

## Steps

1. [x] **Images on 2.14.0** (cards, about 20 minutes, no build). Glimmer and NemoChonk as in production: one picture of 640 x 288 and one of 2048 x 2048, time to the first token, against the 2.13 table in [ENG24](../tuning-radiance-engine/ENG24.md). Also whether a running reply stops meanwhile. Put the result into ENG24.
   - Done 30 December on 2140.1.0, encoder in RAM, small and large picture: NemoChonk 1.31 s and 23.5 s (4.4 s and 55 s on 2.13), Glimmer 19.3 s and 461 s (no faster). Running replies stop during the read on both.
   - Likely cause on Glimmer, from the source: the copy to card memory before a large product (`core/runtime/issue.cpp`, lines 1210 to 1224) accepts only `gemm_nt` with three operands. Glimmer's encoder uses `gemm_nt_bias`, with weight and bias, so its weights are read over PCIe again for every row tile. The largest weight is 52 MiB and fits the scratch area of both card types. The repair is one wider condition. Not built; waits for the owner.
2. [ ] On hold. **Encoder in RAM on the other three layouts** (cards, one start each and the same two pictures). Report cache tokens, experts in RAM and picture times. One yes or no for each layout to the owner. Expected gain below.
3. [ ] **The three kernel patches again** (cards, kernel bench only): rad0112 on the R9700, rad0115 and rad0116 on the XTX, each with and without on the 2.14.0 source, at the row counts the production layouts use. Not faster: remove. rad0112's gain was seen only on 2.11.0 scratch builds, and the notes of the other two ask for a check at each new pin; no such check is on record for 2.13 or 2.14.
4. [ ] **Experts in RAM computed by the CPU** on Qwen4 (cards, one A B B A with a full cache; only if step 2 leaves experts in RAM). Upstream's CPU tail needs experts split by width, while our layout gives each card whole experts. So arm B changes both. Check first, without cards, that this model file and processor qualify.
5. [ ] **Merge packages** (card-free, one pull request for each group, when the group is next touched or before the next bump). See "Consolidate". The composed source must stay the same byte for byte.
6. [x] **Offer upstream.** Decided 30 December 2026 by the owner: no offers and no issues upstream for now. The list below stays for later.
7. [ ] **At each bump**, repeat only the option comparison: options added and removed, and each new one gets a row here. RUM84's hand-over report is the place for it.

## Detailed Solution & Technical Design

### Upstream features we do not use

| Upstream feature | Ours today | Action |
|---|---|---|
| Large image weights staged on the card (new in 2.14, automatic with the encoder in RAM) | Active on Glimmer and NemoChonk, not measured | **Measure: step 1** |
| `vision-tower-placement: ram` | Glimmer and NemoChonk only | **Try: step 2** |
| `vision-tower-placement: disk` (new in 2.14) | no | No. It saves RAM only, and reads the encoder again for a picture after a pause |
| `per-card-budget` | no | **Use** on Qwen4 over three cards, where it is needed (RSC69). No use on equal cards |
| `ngram-placement: ram=DIR` | no | **Try** for shorter model switches (RSC71) |
| CPU tail (`RADIANCE_CPU_TAIL`) | no | **Try: step 4.** Of no use on Flash-Next, where every expert is on a card |
| `prefill-staging: off` (new in 2.14) | on by default | Leave. Flash-Next has no such buffer, as all experts are on cards; Qwen4 pays 182 MiB a card and needs it with a full cache |
| `prefill-span` | no | Leave. Helps where experts are read from RAM. On the 27B: 4 % shorter prompts for 9 % less cache |
| `reply-snapshot` (new in 2.14) | no | Not possible: one card only, and the models it suits run on three |
| `expert-profile`, `expert-pin-top` | our ranking file | Keep ours: it also places experts on helpers |
| `checkpoint-dtype: bf16`, `state-cache-dtype: f16` | f32 | No: both round the state |
| `spec-ngram`, `draft-suffix` | no | Drafting belongs to ENG22 |
| `kv-streaming`, separate prompt cards, adapters, documents, speech, video | no | No use for our models and requests |
| `prefix-cache-save` | used at a model switch by `bc-serve front` | In use |
| Request trace ids in the log (new in 2.14) | no | Free: a client that sends `traceparent` gets its id in our log |

**What step 2 can give**

| Layout | Encoder a card | Expected |
|---|---:|---|
| `flashnext-4gpu` | 857 MiB | 656,400 to 703,576 tokens (seen in a start of RSC70) |
| `qwen4-tp2-xtx-iq8r` | 852 MiB | with a full cache about 3.0 instead of 3.8 GiB of experts a card in RAM, so faster steps then |
| `qwen27b-tp3-long-q8` | 879 MiB | about 35,000 more tokens (4 %); the R9700 sets the limit |

The price in 2.13: a small picture took 4.4 instead of 0.8 s on NemoChonk and 19 instead of 0.7 s on Glimmer, and running replies waited. These three encoders are a quarter of that size.

### Where upstream and we do the same thing

| Area | Upstream | Ours | Verdict |
|---|---|---|---|
| RAM cache | copies everything, needs room for the whole image on disk | overlap, saves what fits, one budget over models | Keep ours. Decided 29 December (RUM79); the file that moves data is upstream's |
| Experts outside the engine card | CPU tail | helper cards (`moe-remote`) | Different things. Keep |
| Uneven cards | whole KV heads, cards without attention, one card family | our ownership patches | Keep. Upstream refuses XTX with R9700 |
| Memory of unequal cards | `per-card-budget`, only with experts | rad0029, only without experts | Both needed |
| Prompt order under load | `prefill-interleave`, `sched-max-wait-ms` | rad0036, on the 27B only | Keep. The direct comparison was never run; do it when the 27B is next on the cards |
| Prompt overlap (`pipelined-prefill`) | two cards, one prompt | three cards, several prompts, beside replies; Glimmer | Keep |
| Several models on one port | fleet | `bc-serve front` | Keep: upstream plans memory anew each time and does not know helpers |
| Kernels | RDNA3 rows of 2.14 | our XTX rows | Upstream's by default. The pairs are kept in the kernel catalogue and GLM11 |
| Drafter's window in snapshots | an option, off | rad0142 turns it on when it applies | Keep, small |

### Consolidate

| Group | Packages today | Into |
|---|---|---|
| Prompt overlap | rad0020, 0025, 0026, 0027, 0030 (0128 is Glimmer's own) | one |
| Uneven ownership | rad0018, 0019, 0064, 0120, 0121, 0125 | one shared part and one for each model |
| RAM cache | rad0078, 0079, 0080, 0081, 0082, 0083, 0132, 0143 | hooks of the `kv-cache` component, as far as upstream's text allows |
| MoE launch choices | rad0112, 0115, 0116 | one, if step 3 keeps more than one |

A package that is still likely to be dropped alone stays alone. History stays in the archive, as for rad0056, which replaced four.

### Offer upstream

| Patch | What it fixes for everyone |
|---|---|
| rad0136 | a long prompt takes lent memory back as it grows: 256K in 50.9 instead of about 63 s on Qwen4 (2.13.0) |
| rad0073 | a memory error while a request runs is no longer treated as a full cache |
| rad0079 | a failed restore is no longer reported as whole |
| rad0146 | the n-gram table is read directly, as the weights are |

Before an offer, check each against upstream's newest version and remove our names from code and text.

### Earlier reviews, not repeated

Options of 2.12: ENG18 (all 204, each with a verdict). Patches against 2.12: [feature table](../../../reference/engines/radiance/models/features.md). 2.13: RUM73. 2.14 kernels, cache and launch layer: RUM79. Features by layout: RSC49. New options since 2.12.1: `per-card-budget`, `kld-progress`, `prefill-staging`, `reply-snapshot`, `spec-ngram-cost`, `grammar-mask-mib` and two limits for making video. None was removed.

## Code Samples & Guidance



## Files

`engines/radiance/patches` (steps 3 and 5), private layout copies in the task folder, [ENG24](../tuning-radiance-engine/ENG24.md). Results under `docs/evidence/`.

## Validation

Steps 1, 2 and 4: one release, stock power, the start log and times to the first token; step 4 also known answers. Step 3: the kernel bench in both orders. Step 5: byte-identical composed source for every recipe, `patch-lint`, the card-free suite.

### Kernel checks prepared on 30 December 2026

The 2140.4.0 production graphs select seven group-256 shapes on the 27B's R9700 and a 2,048 by 512 down projection with 128 local experts on each Qwen4 XTX. For rad0112, compare 1, 8, 16 and 32 rows, keeping the later three- and four-tile tuning on both sides. For rad0115, compare one row and multiples of four through 32, with eight routed slots per row and synthetic routes. Measure the three-card layout's 86-expert R9700 separately.

For rad0116, request chaining at 1, 4, 8, 16 and 32 rows. A standalone HIP launch omits the barrier before a dependent dispatch. If the paired kernel wins clearly, compare Qwen4 with the patch off, on, on and off, using eight real prompts at one client. Collect dispatch timestamps in separate diagnostic starts.

Both versions of all four kernel comparisons compiled. The two serving builds differ only in libr3d-bc.so. Check output bytes before timing each shape, then alternate the order of twelve paired blocks at stock power and record clocks. Card results are pending.

## Effort & Risk

Small to medium. About two hours of cards for steps 1 to 4. A picture with the encoder in RAM can hold up running replies; that is why step 1 comes first.

## Standards



## Acceptance Criteria

- Picture times on 2.14.0 are recorded, and the owner has one yes or no for each of the three layouts.
- Each of rad0112, rad0115 and rad0116 has a 2.14.0 figure or is gone.
- The owner has decided what is offered upstream (30 December: nothing for now).
- The four groups are merged, or a reason is written down.

## Notes



## Change Log

- 2026-12-29T18:41:47.415041+00:00 (created-by): Created by bigcherry-3
- 2026-12-30T03:52:22.574503+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T04:51:11.319044+00:00 (updated-by): Updated: section:validation
