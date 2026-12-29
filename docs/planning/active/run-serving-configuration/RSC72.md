---
id: RSC72
order: 3
plan: run-serving-configuration
state: in_progress
created-at: '2026-12-29T18:38:05.214632+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P1
---

# Say which card holds how many experts, and see it before the start

## Description

The owner, 30 December: "Do we have fine grained control of expert location? Can we be more precise about our allocation."

### What exists today

| Question | Today | Gap |
|---|---|---|
| Which experts are the busiest | a ranking file (`x-bigcherry.handoff.heat`) | none |
| Who gets the busiest | fixed: the engine card, then the `head` helpers in equal parts, then the `tail` helper | the order cannot be stated; it is only visible in helper logs |
| How much a helper holds | `x-bigcherry.helpers[].budget-mib`, otherwise worked out from the card; the tail keeps a quarter of its room | a budget larger than needed stays unused without a message (seen in RSC70, arm E) |
| How much the engine card holds | worked out: as many as fit, the cache takes the rest | **cannot be stated.** Stating `kv-cache-tokens` is the only lever, and it works backwards |
| How the parts of a split model share | `expert-split`, `per-card-budget` (Radiance) | the default gives every card the smallest card's memory (seen in RSC69, arm B2) |
| Single experts pinned to a card | `expert-pin-top` with `expert-profile` (Radiance), on the engine card only | not needed: the ranking does this |
| What came out | counts in the logs and in `status` after the start | nothing before the start |

### Room that stays empty today

**The planner gives experts to the helpers that the engine never lets go.** Four of Flash-Next's layers (34, 44, 46 and 47) hold a few experts in another number format. The engine keeps such a layer whole ("has protected experts; kept local"). The planner does not know this. It hands these layers' experts to the helpers, the engine keeps them, and their places on the helpers stay empty. The same experts then need room on the engine card, and what does not fit there goes to RAM.

| Release 2140.0.0 | Production | One million tokens (RSC70, arm E) |
|---|---:|---:|
| Planned on the helpers | 21,026 | 21,515 |
| Held by the helpers | 19,388 | 19,756 |
| Places left empty | 1,638 (3.9 GiB) | 1,759 (4.2 GiB) |
| Experts in RAM | 0 | 1,757 (4.15 GiB) |
| Unused on the RX 6900 XT | - | 3.25 GiB of its budget |

The heat file puts 1,767 of the experts planned for the helpers in arm E into these four layers, which explains the loss. Read from the model file: 10 of the 25,088 experts have the other format, 2 each in layers 34, 44 and 46 and 4 in layer 47. All other layers are complete, as are all layers of the Qwen4 and NemoChonk files, so only Flash-Next is affected. An earlier version of this page blamed the engine keeping experts that were also planned for the helpers; that was wrong.

With the repair, by arithmetic: arm E fits without RAM, with about 2,070 experts on the RX 6900 XT. Production without the RX 6900 XT (arm F) fits with 56 places to spare. Without the repair F would put about 1,400 experts into RAM.

So the control is good for helpers and missing for the engine card. The most useful piece is seeing the result before a start.

## Steps

0. [x] **First: plan only what the engine lets go** (codex-eng22). Two parts, one pull request:
   - a. `select_owned` in `experts.cpp` leaves out every expert of a layer that the engine will keep, before it ranks. The rule comes from the model file: a routed layer in which some experts lack the standard form. It must be the same rule as the engine's (`helper_map`), and layers switched off for the helpers count too. No layer numbers and no model names. The engine's reserved places (`engine_units`) are filled with these layers first, then with the hottest of the rest. If they do not fit on the engine card, the start says how many GiB go to RAM and why.
   - b. A check after the start: if a helper holds fewer experts than planned, one warning with both numbers and the layers. Today only the logs show it.
   - Later, only if a measurement asks for it: let the helpers compute the normal experts of these four layers and keep just the 10 special ones on the engine. Today the engine card must hold all 2,038 normal ones, busy or not. In these layers the file numbers the normal experts from 0 without gaps, so its numbers are not the model's.
0b. [x] **Keep the reservation when a helper would be left empty** (same pull request as step 0).
    RSC70's A, E, E, A comparison points to an opportunity in the busiest
    experts. If the tail would have no experts, lower the engine reservation
    by the heads' free places plus one, with the protected-layer count as
    its floor. Check the reduced plan before measuring. Keep it if every
    helper can start, otherwise use the first measured plan as before.
0c. [ ] **Reserve expert mover space at full cache.** Use the optional per-rank spare bytes during the engine-first remeasure. Subtract spare bytes before counting whole expert slots, refine at most once and keep protected experts local. If a rank still falls short, report how many of its experts may need RAM when the KV pool is full.
1. [ ] **Print the map.** `bc-serve explain` prints one row per card, before any start:

   ```
   card                 role    experts   GiB    ranking        traffic   from
   gpu2 R9700           engine    5,690   13.4   1-5,690          61 %    measured
   gpu0 RX 7900 XTX     head      9,722   22.9   shared 5,691-    ..      budget
   gpu1 RX 7900 XTX     head      9,722   22.9   shared           ..      budget
   gpu3 RX 6900 XT      tail      1,582    3.7   last             ..      budget
   RAM                                0    0.0
   ```

   (An example of the form; the helper counts are the planned ones, and the traffic figure is invented.) The table must show the planned and the really held count when they differ. The code that decides the owners (`plan_owners`) needs no card. The engine's count comes from the stored plan. Without one the row says "estimated, measured at the first start". `status` prints the same table with the real counts after a start. Traffic is the share of the ranking file's counts, where the file has counts.
2. [ ] **State the engine card's share.** One key, `x-bigcherry.engine-experts`: `auto` (default, as today), a number of experts, or a size (`{mib: N}`). The cache takes what is left. The value replaces the measured one in the same place (`engine_units`), so there is no second way of planning. Then "one million tokens of cache, the rest on the helpers" is one line, and the start checks that the rest fits.
3. [ ] **Refuse or say.** Before the start: if the experts do not fit on the cards, say how many are left over, how many GiB are missing and on which card there is room. With a stated share this stops the start, unless the layout allows RAM. If a budget is more than what is left to hold, say how much stays unused.
4. [ ] **State the order, only if a measurement asks for it.** Today's order is engine, head, tail. A layout with another fastest card would need `rank: 1, 2, 3` on the cards. Do not build it before such a layout exists.
5. [ ] The same table for split models (`expert-split`): count and GiB per card, memory budget per card, and a hint when `per-card-budget` would free room. Qwen4 on three cards is the test.
6. [ ] Docs: one page, "Where the experts go", with the table above and an example for each lever.

Order: 0, 0b, 0c, 1, then 2 and 3 together, then 5 and 6. Steps 1 to 3 need no cards until one start proves the counts.

## Detailed Solution & Technical Design

- Step 1 calls `plan_owners` with the same policies, budgets and card types as the start does. One function builds the table for `explain`, `status` and the start log. It must not start a process or open a card. Reading the ranking file and the model's header is enough.
- Step 2 sets `OwnerPolicy::engine_units`. `derive_engine_first` still runs and becomes the upper bound: a stated number above it is refused with the measured limit. A stated number is part of the plan's key; `auto` leaves today's keys unchanged.
- Fewer experts on the engine card means that the cache grows up to its worst case. `kv-cache-tokens` beside `engine-experts` is an error that names both, as each decides the other.
- No model names and no card names in the code. The key goes through the settings contract like the others.
- Nothing changes for a layout that does not use the key.

## Code Samples & Guidance



## Files

`engines/radiance/components/serving`: `experts.cpp`, `rank_demand.cpp`, `session.cpp` (the engine-first round), `config_loader.cpp`, `contract/serving.toml`, `explain`/`status` output, tests; `docs/reference/engines/radiance`.

## Validation

Step 0, without cards: use the real model and heat file. No helper may hold
an expert on a protected layer. Verify that the owner sets are disjoint
and cover every expert. Arm E must fit in its measured budgets. Qwen4 and
NemoChonk must keep byte-identical maps. On the production budgets check
the one-expert tail and all 2,500 hottest experts on the engine.

On cards after step 0 (bigcherry-4): run production's file on the old and
repaired builds, A, B, B, A. Only the expert plan differs. Record measured
owners of the 2,500 busiest experts, ms per step and tokens per step at 1,
4 and 8 clients. Both plans report the actual experts in RAM, and each
helper reports whether it holds its planned experts. Repeat arm E next.

Without cards: the table for all five production layouts equals the counts in a recorded start of each; a stated engine share gives owners without overlap or gap; too large, too small, zero and not fitting are refused with numbers; `auto` leaves plan keys and owner maps byte-identical. On cards: one start of Flash-Next with a stated share, counts equal to the table, no expert in RAM, known answers; speed only through RSC70.

Step 0c: replay the measured rank facts and the real owner map for stated-cache E and unstated production. E should reserve 3,486 normal experts on the engine and assign 2,148 to the tail, with both heads at 9,722. Production should retain 4,086 on the engine. Test old receipts, uneven per-rank capacity and a shortfall after the single refinement. On stock power, run a size start for both layouts. Verify the stated and automatic KV totals, helper planned and held counts, zero expert RAM and a known answer.

## Effort & Risk

Medium. Steps 0 to 2 change the plan of layouts with helpers; the unchanged plan keys of all others are the guard.

## Standards



## Acceptance Criteria

- [ ] Planned and held experts are equal on every helper, and no expert is in RAM while a helper has room.
- [ ] `explain` shows for every production layout which card holds how many experts, and a start agrees with it.
- [ ] The engine card's share can be stated in one line, and the cache takes the rest.
- [ ] No budget stays unused and no expert goes to RAM without a message.
- [ ] Layouts that do not use the new key plan exactly as before.

## Notes

**Card-free replay, 30 December.** Arm E's measured budgets cover all 25,078 normal routed experts with 3,563 on the engine and 9,722, 9,722 and 2,071 on the helpers. The helpers hold none of the 2,038 normal experts from protected layers. Qwen4 and NemoChonk produce byte-identical owner maps. On the production budgets the initial 5,690-engine reservation leaves the heads at 9,694 each and the tail empty. Releasing 57 leaves 5,633 on the engine and assigns 9,722, 9,722 and one to the helpers. All 2,500 hottest normal experts stay with the engine. The raw card-free receipts are under `artifacts/RSC72/arm-e-owner-plan`. The production A/B/B/A remains the card check.

**First production start on the repaired build, 30 December.** Planned and held counts matched on the three helpers at 9,722, 9,722 and 1,548. The engine held all 4,086 of its experts, with zero expert weights in RAM. Cache capacity was 941,800 tokens against the installed production control's 656,400, with the 524,288-token session limit. Both the start canary and the separate known-answer check passed, and the server stopped cleanly. At this measured reservation the tail already had experts, so the bounded retry was only exercised by the host replay. The raw startup receipts are under `artifacts/RSC72/first-production-start`. The timed A/B/B/A remains with bigcherry-4.

Production A/B/B/A for #4104 is recorded in [the evidence table](../../../evidence/2026-12-30-rsc72-expert-placement/README.md). The repaired stated-cache E start left 81,100,800 bytes of expert weights in RAM because the gross reservation did not account for the mover's spare. Step 0c addresses that separate finding.

**Card-free replay, 30 December.** Arm E's measured budgets cover all 25,078 normal routed experts with 3,563 on the engine and 9,722, 9,722 and 2,071 on the helpers. The helpers hold none of the 2,038 normal experts from protected layers. Qwen4 and NemoChonk produce byte-identical owner maps. On the production budgets the initial 5,690-engine reservation leaves the heads at 9,694 each and the tail empty. Releasing 57 leaves 5,633 on the engine and assigns 9,722, 9,722 and one to the helpers. All 2,500 hottest normal experts stay with the engine. The raw card-free receipts are under `artifacts/RSC72/arm-e-owner-plan`.

**First production start on the repaired build, 30 December.** Planned and held counts matched on the three helpers at 9,722, 9,722 and 1,548. The engine held all 4,086 of its experts, with zero expert weights in RAM. Cache capacity was 941,800 tokens against the installed production control's 656,400, with the 524,288-token session limit. Both the start canary and the separate known-answer check passed, and the server stopped cleanly. At this measured reservation the tail already had experts, so the bounded retry was only exercised by the host replay. The raw startup receipts are under `artifacts/RSC72/first-production-start`.

Production A/B/B/A for #4104 is recorded in [the evidence table](../../../evidence/2026-12-30-rsc72-expert-placement/README.md). The repaired stated-cache E start left 81,100,800 bytes of expert weights in RAM because the gross reservation did not account for the mover's spare. Step 0c addresses that separate finding.

## Change Log

- 2026-12-29T18:38:05.214632+00:00 (created-by): Created by bigcherry-3
- 2026-12-29T19:37:52.908164+00:00 (state-transition): State: pending → in_progress
- 2026-12-29T19:37:57.357395+00:00 (updated-by): Updated: section:steps, section:validation
- 2026-12-29T20:04:49.199113+00:00 (updated-by): Updated: section:notes
- 2026-12-29T20:33:58.984486+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9902
- 2026-12-29T21:31:36.925263+00:00 (updated-by): Updated: section:steps, section:validation, section:notes
- 2026-12-29T21:32:52.940162+00:00 (updated-by): Updated: section:steps
- 2026-12-29T21:34:56.869218+00:00 (updated-by): Updated: section:notes
