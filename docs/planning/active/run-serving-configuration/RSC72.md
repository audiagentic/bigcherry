---
id: RSC72
order: 3
plan: run-serving-configuration
state: pending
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

0. [ ] **First: plan only what the engine lets go** (codex-eng22). Two parts, one pull request:
   - a. `select_owned` in `experts.cpp` leaves out every expert of a layer that the engine will keep, before it ranks. The rule comes from the model file: a routed layer in which some experts lack the standard form. It must be the same rule as the engine's (`helper_map`), and layers switched off for the helpers count too. No layer numbers and no model names. The engine's reserved places (`engine_units`) are filled with these layers first, then with the hottest of the rest. If they do not fit on the engine card, the start says how many GiB go to RAM and why.
   - b. A check after the start: if a helper holds fewer experts than planned, one warning with both numbers and the layers. Today only the logs show it.
   - Later, only if a measurement asks for it: let the helpers compute the normal experts of these four layers and keep just the 10 special ones on the engine. Today the engine card must hold all 2,038 normal ones, busy or not. In these layers the file numbers the normal experts from 0 without gaps, so its numbers are not the model's.
0b. [ ] **A helper that is not needed.** After 0, the other cards can hold every expert of Flash-Next, so the RX 6900 XT may be left with none. The planner then drops the engine's reservation ("helper_would_be_empty"). Keep the reservation and give that helper the smallest share it can start with, and say that the layout does not need it. Whether it should stay in the layout is what arm F tells.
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

Order: 0, 0b, 1, then 2 and 3 together, then 5 and 6. Steps 1 to 3 need no cards until one start proves the counts.

## Detailed Solution & Technical Design

- Step 1 calls `plan_owners` with the same policies, budgets and card types as the start does. One function builds the table for `explain`, `status` and the start log. It must not start a process or open a card. Reading the ranking file and the model's header is enough.
- Step 2 sets `OwnerPolicy::engine_units`. `derive_engine_first` still runs and becomes the upper bound: a stated number above it is refused with the measured limit. A stated number is part of the plan's key; `auto` leaves today's keys unchanged.
- Fewer experts on the engine card means that the cache grows up to its worst case. `kv-cache-tokens` beside `engine-experts` is an error that names both, as each decides the other.
- No model names and no card names in the code. The key goes through the settings contract like the others.
- Nothing changes for a layout that does not use the key.

## Files

`engines/radiance/components/serving`: `experts.cpp`, `rank_demand.cpp`, `session.cpp` (the engine-first round), `config_loader.cpp`, `contract/serving.toml`, `explain`/`status` output, tests; `docs/reference/engines/radiance`.

## Validation

Step 0, without cards: with the real model file and heat file, the planned helpers hold no expert of the four layers, no expert is planned twice or lost, and arm E's budgets leave none over; a model without such layers gives byte-identical plans (Qwen4 and NemoChonk checked). On a card, one start of arm E and one of production: planned equals held on every helper, 0 bytes of experts in RAM.

Without cards: the table for all five production layouts equals the counts in a recorded start of each; a stated engine share gives owners without overlap or gap; too large, too small, zero and not fitting are refused with numbers; `auto` leaves plan keys and owner maps byte-identical. On cards: one start of Flash-Next with a stated share, counts equal to the table, no expert in RAM, known answers; speed only through RSC70.

## Acceptance Criteria

- [ ] Planned and held experts are equal on every helper, and no expert is in RAM while a helper has room.
- [ ] `explain` shows for every production layout which card holds how many experts, and a start agrees with it.
- [ ] The engine card's share can be stated in one line, and the cache takes the rest.
- [ ] No budget stays unused and no expert goes to RAM without a message.
- [ ] Layouts that do not use the new key plan exactly as before.

## Effort & Risk

Medium. Steps 0 to 2 change the plan of layouts with helpers; the unchanged plan keys of all others are the guard.

## Change Log

- 2026-12-29T18:38:05.214632+00:00 (created-by): Created by bigcherry-3
