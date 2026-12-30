---
id: ENG24
order: 28
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-28T02:36:44.710368+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P3
---

# Vision tower on one card, copied into idle cache memory when an image arrives

## Description

Owner, 28 December 2026: a design, no build yet. Image weights (the vision tower) should be on a card only while an image is being read, so that the memory serves the cache or the experts the rest of the time.

Upstream 2.13.0 has two fixed settings, chosen at start: `vision-tower-placement: vram` keeps the tower on every card, `ram` leaves it in host memory and reads it over the link for each image. Time to first token on three cards, 2130.7.0:

| Model | Image | Prompt tokens | Tower in RAM | Tower on the cards |
|---|---|---:|---:|---:|
| NemoChonk | 640 x 288 | 281 | 4.4 s | 0.77 s |
| NemoChonk | 2048 x 2048 | 3,097 | 55 s | 12.6 s |
| Glimmer | 640 x 288 | 376 | about 19 s | 0.66 s |
| Glimmer | 2048 x 2048 | 4,252 | 430 s (one sample) | 16 s |

Both production layouts keep the tower in RAM today.

Other requests wait too: a pass runs between steps, and a 2048 x 2048 image is one pass. With the tower in RAM every running reply stops for most of that time.

**Finding.** Every rank runs the whole tower, and the engine reads back only rank 0's result. It then copies those rows to all cards with the prompt. The work and the tower memory of the other cards are not used. So the design has two parts, and the first may be enough for some models:

1. Run the tower on one card.
2. Copy it there when an image arrives, into cache memory that no conversation holds.

## Steps

Nothing is built before the owner says so. One pull request each.

- [ ] **0. Two readings on the cards** (S, about 20 minutes, no code). NemoChonk with the tower on the cards: cache tokens, experts moved to RAM, prompt and reply speed against the tower in RAM. Encoder time of one image on each card type, from a debug trace. On the 6900 XT: the tower's products and attention with the kernel bench, at both models' sizes (no engine code). They decide between one rank, the 6900 XT and the swap.
- [ ] **1. One card runs the tower** (M). For both present settings. The planner puts the tower only on the chosen rank. The other ranks skip the pass.
- [ ] **2. An image card outside the rank group** (M). First if step 0 confirms the estimate. A layout names the card by its type, as it does for helpers. NemoChonk also needs its attention row for RDNA2 (S; a fast form is separate work, M).
- [ ] **3. `vision-tower-placement: swap`** (M). Only if a layout still needs it after step 2. The tower stays in pinned RAM, is copied into free cache blocks when an image arrives, and is given back when the cache needs them.
- [ ] **4. Layout and documentation** (S). Test layouts with the chosen placement, the settings page and the measured table. Only the owner changes a production layout.

## Detailed Solution & Technical Design

### What exists upstream (2.13.0, read from the source)

| Part | Where | Use here |
|---|---|---|
| Tower weights are marked "read once per request" (`RAD_ACCESS_PER_REQUEST`); the audio encoder has the same mark | `core/place/planner.cpp`, `pin_towers` | selects what to move, with no model names |
| With `ram`, one pinned copy is shared by all ranks | same | stays the source of every copy |
| A weight's address is looked up when an operation is issued (`Ctx::resolve_weight`, residency table) | `core/runtime/issue.cpp` | a move is a new address, with no mapping change |
| The cache can lend its top blocks, never one that is held, and takes them back on demand (`KVManager::spare_tokens`, `set_loan`, `set_reclaim`) | `core/mem/kv.h` | the room for the tower |
| A pass runs between steps with nothing in flight, and is waited for before it returns | `core/engine_mm.cpp`, `run_encodes` | the safe moment to change an address |
| Only rank 0's output is read back; the rows reach every card from host memory | `run_encodes`, `BatchBuilder::stage_mm_rows` | one card is enough |

Upstream's model parking can also move memory out and back at the same address. It needs a quiet engine and a flush of the cards' address caches, so it is not used here.

### Part 1: one card

The rank is chosen at start, by cost:

1. smallest loss for the serving plan: cache tokens lost for the whole group (the cache is as long as its shortest rank allows), or experts pushed to RAM;
2. then the shortest copy plus encoder time.

For NemoChonk this should be the R9700. All experts are on the cards, and each XTX holds only 181 MiB of cache and has about 0.9 GiB free, so 3.11 GiB there would push experts to RAM. The R9700 holds 21.2 GiB of cache. The tower would cost it about 390,000 of 2.67 million tokens if it stayed there, and nothing if it is swapped.

The R9700 has the slowest link (four lanes). For reading in place, with no copy, the best card is therefore an XTX. The two choices are separate: one rank for a tower in card memory, one for reading from RAM.

The cards' kernels differ, so another rank's rows can differ in rounding. The check is the error of the rows against rank 0's, not equality.

### Part 2: where the room comes from

| Source | Cost to give back | Decision |
|---|---|---|
| Cache blocks nobody holds | none: the RAM copy of the tower is still there | first |
| Blocks of finished conversations that already have a RAM copy | that conversation is copied back at its next message, as today after an eviction | second, oldest first, only as many as needed |
| Experts that have a RAM copy | they are read over the link in every step until copied back, so all replies slow down | no |
| A reserved area | the same memory the swap is meant to save | no |
| The engine's working memory (activation arena) | an image pass needs all of it | no |

A conversation without a RAM copy and a running request are never touched.

The loan is counted in cache blocks and is equal on every card. On the chosen card it is one stretch in the cache memory of each layer. Tower weights are placed in those stretches one by one; a weight is never split. At start the engine works out the smallest loan that fits all of them, and prints it. If a single weight is larger than the longest possible stretch, `swap` falls back to reading in place and says so.

Where the cache already lends blocks to experts (Qwen4 today), experts take the top of the loan and the tower the part next to the cache. A growing cache then takes the tower's part first, which costs one change of addresses.

### Option: the RX 6900 XT as the image card

The owner asked whether this card would help. **Yes, for the layouts that leave it idle: NemoChonk, Glimmer, 27B and Qwen4.** Only Flash-Next uses it, for experts. The tower would stay on it all the time, so these layouts need no swap, no loan and no engine memory at all.

**Can the tower run on a card that is not a rank?** Upstream has no such path, but nothing in the design prevents it:

- The tower uses no exchange between cards, no cache and no expert. It is the same graph for one card as for three.
- Its input (image patches) and its output (finished rows) already pass through host memory. At most some tens of MiB an image, so the card's slow link (3.3 GiB/s measured) costs milliseconds.
- The scheduler already holds back only the request that waits for its image.
- Our engine already runs ranks on different card types, each with its own kernels.

**What it takes:** one more device context in the engine process, outside the rank group. It builds the model's graph for one card, loads only the weights marked "read once per request", reserves memory for an image pass only, and has its own thread. The engine thread hands it an image and goes on with its steps; finished rows are marked done as today. A separate helper process would work too, but needs its own protocol and gains nothing here.

That thread brings a second gain: **running replies no longer stop during an image.** With every other option they do.

**Kernels.** The RDNA2 build of upstream's shared kernels and upstream's RDNA2 library are already part of our release.

| Tower | Matrix products | Attention | Missing for the 6900 XT |
|---|---|---|---|
| NemoChonk (head width 128) | RDNA2 library | `embed_attn`, only for cards with matrix units | one small kernel row over the RDNA2 attention for width 128 |
| Glimmer (head width 96) | RDNA2 library | shared kernel, the one the other cards use today | nothing found |
| 27B, Qwen4, Flash-Next | RDNA2 library | RDNA2 library, a fast form for widths 64 and 72 | nothing found |

"Nothing found" is from the source. The start check for missing kernels on the card is the proof.

**Speed, estimated and not measured.** Arithmetic of one pass, and upstream's rates for an RX 6700 XT scaled by 1.75 to the 6900 XT (about 15 TFLOP/s for products; attention 1.4 with the plain kernel and 5 with the fast form):

| Image | Products | Attention | 6900 XT, encoder only | Today, tower in RAM | Tower on the engine's cards |
|---|---:|---:|---:|---:|---:|
| NemoChonk 640 x 288 | 3.6 TFLOP | 0.3 | 0.3 to 0.5 s | 4.4 s | 0.77 s |
| NemoChonk 2048 x 2048 | 40 TFLOP | 36 | 10 to 28 s | 55 s | 12.6 s |
| Glimmer 640 x 288 | 5.2 TFLOP | 0.2 | 0.4 to 0.6 s | about 19 s | 0.66 s |
| Glimmer 2048 x 2048 | 61 TFLOP | 21 | 8 to 19 s | 430 s | 16 s |

The last two columns are measured times to the first token and include reading the prompt. So small images should be about as fast as on the engine's cards. Large ones depend on attention: NemoChonk needs a fast form for width 128 to match them. The present fast form keeps a whole head in one thread's registers, and width 128 does not fit that way, so it is new kernel work. The plain form is already better than RAM.

**Cost.** 3.1 to 3.2 GiB for the tower and an estimated 1 GiB of working memory, of 16 GiB. The rest stays free, for example for a small coordinator model, which would then slow down during an image. The pinned copy of the tower in RAM can be dropped after loading. The card draws power during a pass.

**Flash-Next is different.** Its helper on this card had 13.3 GiB of experts planned of a 14.95 GiB budget. The tower (0.84 GiB) and its working memory might just fit. But almost every step waits for that helper's experts, and a dispatch of the tower cannot be interrupted, so replies would wait behind it. Passing the card on after each layer limits the wait to one layer, tens to hundreds of milliseconds for a large image. Recommendation: keep Flash-Next's tower on the R9700.

**Compared with the swap:** no copy, no cache lost, no shared loan and no risk to conversations, and replies continue. It needs a free card, and its large images may be slower. It also uses part 1's work, since "which card runs the tower" then includes cards outside the rank group. **Recommendation: measure it first (step 0), build it before the swap, and build the swap only if a layout still needs it.**

If the card is absent, busy or lacks a kernel, the engine says so at start and uses the next placement (one rank, or RAM).

### Cost of a copy, estimated

From earlier copy measurements on this host: 12.4 GiB/s to an XTX, 6.3 GiB/s to the R9700, and about half of that on the R9700 while the first x8 card reads host memory.

| Model | Tower | To an XTX | To the R9700 |
|---|---:|---:|---:|
| NemoChonk | 3.11 GiB | 0.25 s | 0.5 to 0.9 s |
| Glimmer | 3.24 GiB | 0.26 s | 0.5 to 1.0 s |
| 27B | 0.86 GiB | 0.07 s | 0.14 to 0.25 s |
| Flash-Next | 0.84 GiB | - | 0.13 to 0.25 s |
| Qwen4 | 0.83 GiB | 0.07 s | - |

The smallest measured gain from a tower in card memory is 3.6 s an image, so a copy pays from the first image. No setting for this is needed.

### How long it stays

No timer. The tower stays until one of these happens:

- the cache needs the blocks: given back at once;
- experts wait for the same memory: it is given back when the link bytes they have read since the last image equal the size of the tower. By then keeping it has cost as much as copying it again.

So several images in one request and requests in a row use one copy. If there are no experts in RAM, idle memory costs nothing and the tower simply stays.

### With other work on the cards

- **Replies running:** the copy goes in pieces on the transfer stream beside the steps. The image request waits for it, the others do not. A step shares the link with one piece at most. The pass itself still stops all replies while it runs, as today.
- **Cache asks during the copy:** no further piece is issued, the running piece is waited for, then the blocks are given back. The image is read in place or tries again.
- **Cache asks during a pass:** cannot happen; both run on the engine's own thread, and a pass is waited for before it ends.
- **No room:** the pass reads in place, as `ram` does today. A request never fails or waits for room.
- **Several requests with images:** upstream already queues them, does not repeat an image whose rows are done, and skips one that a cached prompt covers.
- **Drafting, pipelined prefill, work issued ahead:** a pass starts only when no step is issued ahead. This is upstream's rule and does not change.
- **Helpers and their prequeue:** helpers wait during a pass on a rank, as today. A tower on a helper's own card is possible but not recommended; see the 6900 XT option.
- **Live expert moves:** off for Flash-Next. They use the experts' own memory, not the loan. If they are on, both share the card's transfer queue, one piece at a time.
- **Recorded passes:** a pass that names a weight by address is recorded again after a move. Only image passes name tower weights.
- **Audio:** the same mark, the same path. If a model has both encoders, only the one the pass needs is copied.
- **Loading another model (RSC38):** the copy is dropped with the cache; the RAM copy goes with the engine.

### Which models gain

| Layout | Today | Expected |
|---|---|---|
| NemoChonk, three cards | RAM | large images about 13 s instead of 55 s, no cache or experts lost |
| Glimmer, three cards | RAM; a large image takes 430 s | the same; on the cards the tower costs 680,000 of 2.43 million tokens |
| 27B, three cards | 879 MiB on each card | a few per cent more cache, images as now plus the copy |
| Qwen4, two cards | 852 MiB on each card | that memory for experts; the tower competes with them for the loan |
| Flash-Next, one engine card | 857 MiB | about 800 more experts on the card by upstream's own count for a similar case |

Only the first two are image problems. The others are a small gain in memory and need part 2 to be free of loss.

### Separate configs for images and text

| Config | Setting | Good for |
|---|---|---|
| text only | `mm-max-patches: 0` | no tower in RAM either (0.8 to 3.2 GiB), smaller working memory; image requests are refused |
| images often | `vram` on one card | no first copy, and no fallback when the cache is full |
| images now and then | `swap` | full cache for text, the first image waits for the copy |

Recommendation: with the 6900 XT as image card one config serves both uses, since text loses nothing. Without it: `swap` as the one setting for a layout, if step 3 shows no loss for text. A separate text config then saves RAM only. A separate image config makes sense only where the cache is nearly always full. Both would be test layouts first; the owner decides on production ones.

## Code Samples & Guidance

```text
at start, placement = swap:
    plan memory exactly as for ram              # tower in pinned RAM, cache keeps the card memory
    towers = units with access PER_REQUEST and no expert
    for each rank:
        loan[rank] = smallest block count whose stretches hold every tower weight unsplit
    rank = least (loan tokens, copy time + encoder time)
    reader = rank with the fastest link          # for reading in place
    print rank, loan, reader

before a pass (engine thread, no step in flight):
    if tower.state == resident:   run on `rank`
    else if tower.state == absent and make_room():  start_copy()
    if tower.state == copying:
        if copy done:  wait for the stream; publish card addresses; state = resident; run on `rank`
        else:          leave the image queued; let replies step; return
    else run on `reader`, weights read in place

make_room():
    need = loan[rank] + tokens lent to experts
    if spare_tokens() < need:
        evict finished entries that have a RAM copy, oldest first, until enough
        if still not enough: return false
    set_loan(need) on every rank                  # refused if any block is held
    return true

start_copy():
    place weights largest first into the stretches
    issue one piece; each engine loop issues the next when the last has landed

cache reclaim(tokens it can still lend):
    if tower's part is above that:
        stop issuing; wait for the piece in flight
        publish RAM addresses; state = absent     # no copy back
    then the experts' reclaim, as today

loan tick (each 100 ms):
    if state == resident and no image queued and experts are read from RAM:
        paid += bytes of those reads that this room would have saved
        if paid >= tower bytes: publish RAM addresses; give the room to the experts
    a new image sets paid = 0

the pass:
    only the chosen rank issues; the others join the barrier and return
    read back from the chosen rank, not rank 0
    stop the pass on an error as today
```

The chosen rank is a plan value. Nothing here names a model, a card or a slot.

## Files

Engine patch on upstream 2.13.0, one patch folder for each part:

- `core/engine_mm.cpp`: which rank runs and is read back; copy before a pass.
- `core/place/planner.cpp`, `planner.h`: tower on one rank; stretches and loan size.
- `core/engine_bringup.cpp`: rank choice, budget, the reclaim hook also without expert lending.
- `core/engine.cpp`: the loan tick.
- `core/config.cpp`, `core/rad_core.h`: the third value `swap`.
- A small unit for the tower's state and placement, testable with no card.

`bc-serve` passes the setting through. Its memory plan for `swap` is the one for `ram`.

Documents: `SETTINGS.md`, "Where the image encoder lives" in `BIGCHERRY_FEATURES.md`, the model pages.

## Validation

In this order; stop at the first failure.

1. **Step 0, before any code.** If the time of a pass is set by the encoder and not by the weights' place, or the towers cost NemoChonk less than its spread, reconsider the item.
2. **No card:** weights placed without overlap or split in uneven stretches; a loan never covers a held block; reclaim while absent, copying and resident; fallback when it cannot fit.
3. **One card run a model, part 1:** rows of the chosen rank against rank 0's within the kernels' own difference; the same answer to the picture checks of Gate E; memory of the other cards.
4. **NemoChonk, part 2:** the two image sizes above, first image and second. Then an image while four replies run: longest gap of a reply. Then a full cache: the image is answered from RAM and no conversation is lost.
5. **Text:** prompt and reply speed, cache tokens and experts on the cards equal to `ram`. A pair of runs is enough if the plans are equal.
6. **Fault test:** reclaim forced in every state while images are being read; answers stay correct.

Stop rules: a cache block changes while lent back; a request fails for lack of room; text speed is lower.

## Effort & Risk

Step 0: S. Step 1: M. Step 2: M. Step 3: M, the main work is the shared loan. Step 4: S.

- **A wrong address after a reclaim** would let the tower's copy overwrite a conversation, or the encoder read cache data. Hence one owner of the state, changes only between steps, and the fault test.
- **Two users of one loan** (experts and tower). Models whose cache lends nothing today (NemoChonk, Glimmer, 27B) do not have this case. Do them first.
- **Copy against replies:** pieces share host memory traffic with the exchange between cards. Measured in validation 4.
- **The estimate of copy time** is from separate copy tests, not from this path.
- Part 1 is also useful to upstream. Offering it needs the owner's approval.

## Standards

- docs/standards/ARCHITECTURE_STANDARDS.md
- No model name, card or slot in the engine; no hand-picked constant.
- Any repeatable gain ships; only a loss rejects.
- Layouts are not part of a release, and only the owner promotes one to production.

## Acceptance Criteria

- The tower is held and run by one card, and image answers are as before.
- With an image card outside the rank group: text has the same cache, experts and speed as with `ram`, running replies continue during an image, and both image sizes are faster than with `ram`.
- With `swap`, a text-only server has the same cache, the same experts on the cards and the same speed as with `ram`.
- The first image costs at most the copy more than with the tower on the card; further images cost nothing extra while the memory is idle.
- With a full cache an image is still answered, and no conversation without a RAM copy is dropped.
- The start log names the card, the loan and the reason, or why `swap` is not possible.
- The owner has the measured table and one recommendation for separate image and text configs.

## Notes

2026-12-28: created at the owner's request, passed on by the lead. Design only; the source of 2.13.0 was read, nothing was run for it. The image times are the lead's measurement of the same day. Tower sizes, cache sizes and free memory are from start logs of 2130.7.0. NemoChonk's cache and expert figures with the tower on the cards are still to come (step 0).

The lead's first estimate was 0.5 to 1 s for a copy, which agrees with the table.

2026-12-28: the owner asked for the RX 6900 XT as an option. Judged from the source; its speed is an estimate until step 0.

2026-12-28, step 0, correctness on the RX 6900 XT: 502 kernel cases of Glimmer's tower against the reference, none failed. Sizes up to 1,024 rows, and no write outside a buffer. Attention at head widths 64 and 128 agrees too. Not done: the speed on this card and the readings on NemoChonk.

2026-12-28, found by the same run: an image card must declare only the tower. NemoChonk's whole graph is refused on RDNA2, because `rmsnorm_had_quant_i8g` with group 128 has no kernel there.

**Later, 28 December.** Set aside by the owner until GLM11, RSC38, KSR05, RSC52 and RUM70 are done. Resume with the rest of step 0.

30 December 2026, 2140.1.0: with the encoder in RAM, pictures are faster on NemoChonk and not on Glimmer; times and likely cause are in [RUM91](../patching-radiance-upstream/RUM91.md) step 1. In production Glimmer leaves 9.67 GiB of the R9700 free and its encoder takes 3.58 GiB, so step 1 (that card alone runs it) should cost Glimmer no cache.

## Change Log

- 2026-12-28T02:36:44.710368+00:00 (created-by): Created by bigcherry-3
- 2026-12-28T02:37:38.506451+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-28T11:53:49.100534+00:00 (updated-by): Updated: order=21, priority='P3'
- 2026-12-28T23:40:36.962648+00:00 (updated-by): Updated: order=16
- 2026-12-29T10:24:22.338046+00:00 (updated-by): Updated: order=18
