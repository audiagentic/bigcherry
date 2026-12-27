---
id: RSC64
order: 5
plan: run-serving-configuration
state: pending
created-at: '2026-12-27T04:25:38.386805+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
priority: P1
work: M
---

# One settings reference, fewer repeated values, and numbers the engine should work out itself

## Description

The owner asked for a review of the settings and for documentation. On 27 December 34 layouts use 51 different keys. What a key means, what happens when it is left out and when to set it is spread over `layouts/radiance/README.md`, `LAYOUTS.md`, the serving README and the feature pages. Many layouts repeat the same value, and some state numbers that somebody once worked out by hand.

This item writes the reference, finds the values that can go, and lists the numbers that should be derived. It deletes no layout and changes no production layout: those wait for the owner.

## Steps

1. [x] **Reference page.** One page for every key a layout may contain. No cards. S.
2. [x] **Repeated values.** For every key and layout: does leaving it out give the same start? No cards for the comparison. S. Nothing was removed ([record](../../../evidence/2026-12-28-rsc64-settings/README.md)).
3. [x] **Hand-typed numbers.** A list with the rule that would replace each number, or the reason it stays. No cards. S. `kv-cache-tokens` against experts-first is left to the next start of each layout.
4. [ ] **Report to the owner**: the values that can be dropped, and the numbers worth a rule, as one table with one recommendation. Test layouts may be cleaned in the PR of step 2; production layouts only after the owner agrees.

bigcherry-4 implements after NCK27 part A. bigcherry-3 reviews.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

`kv-cache-tokens` is stated as 524,288 in 11 files and as 1,048,576 in 5 (main, 27 December). Compare each with what the experts-first rule of NCK27 gives. A capacity that was reserved on purpose stays.

Enumerate the production and test entries separately from index.toml. Cross-check the YAML paths (5 production, 29 test here). Count a setting by its full path with model and helper names normalized, keeping values such as false, 0, auto and omission distinct. For each key compare explain JSON with one key omitted and then with all proposed omissions. Ignore only provenance, plan identity and path noise. Require identical effective settings including kernel order, context, expert placement and defaults. If a load-time rule cannot be proven from the pin, keep the setting. Preserve explicit measured overrides. Present one owner table with scope, current value, omitted value, source of decision, recommendation and remeasurement cost. Update SETTINGS.md, LAYOUTS.md, layouts/radiance/README.md and the coverage fixture. This inventory makes no layout changes and needs no model.

## Detailed Solution & Technical Design

**Step 1, the page** `docs/reference/engines/radiance/SETTINGS.md`. One table per group: model and cards, sessions and cache, experts and helpers, drafting, prefill, exchange between cards, host memory, server and power. Columns: key, meaning in one sentence, allowed values, **when left out**, when to set it, link to the feature page for more.

- The names, allowed values and defaults of Radiance's own keys come from the pinned engine's option table, those of `x-bigcherry` from its schema. Where the default is decided at load (`decide(...)` in the engine), the page gives the rule and not a number.
- A test compares the page with the keys: every key used in `layouts/radiance` has a row, and every row names a key that exists. So a new key cannot arrive without its line. The test needs no engine for the first half; the second runs where the pinned options are available.
- The other pages keep their explanations and lose their own lists of keys and defaults; they link here. No second table.
- `kv-cache-priority` from NCK27 is part of it.

**Step 2, repeated values.** For each layout and key, write a copy without the key and compare `bc-serve explain --json`. The effective values must be equal; the field that says where a value came from may change from the config to the default. No start and no card.

- `explain` cannot see values the engine decides at load. For those keys, read the rule in the engine and compare it for this layout. If that is not certain, the key stays and the table says why.
- Remove keys together only after comparing the final file again: two keys can depend on each other.
- A value that equals the default today and guards a measured choice stays, with one comment line. Examples to check: `p2p: "off"`, `tp-wire: exact`, `draft-hybrid: "off"`.
- Leaving out a key changes the layout's hash, so the next start measures its memory plan again. Say so in the PR.

**Step 3, numbers typed by hand.** Candidates from the 34 layouts:

| Key | Values in use | What to find out |
|---|---|---|
| `kv-cache-tokens` | 524,288 (11), 1,048,576 (6) | One session of the longest length each time. Experts first from NCK27 gives the experts and then more cache. Keep only where a layout wants less cache |
| `host-pool-mib` | 0, 2,048, 8,192, 49,888 | The launcher derives the pool. NCK27 part B covers `nemochonk-tp3-xtx` |
| `expert-split` | 128,128; 204,204,104; 164,164,184 | From each card's memory left after everything else, and its speed. Equal cards: the equal split is the default |
| `tp-ownership` | five strings | Shares by measured time of each card. Related work: NCK16 and NCK26. A list entry only |
| `tune-pin` | seven strings, mostly equal | What the tuner picks by itself on these cards; pins hide later improvements |
| `max-num-batched-tokens` | 2,048 (22), 4,096 (1) | What the engine takes when left out |
| `checkpoint-interval` | 4,096 (16) | The same |
| `pipelined-prefill-min-rows` | 256 (4) | From the measured crossing of the two paths |
| `max-model-len` | ten layouts | Derived from the model and the cache since rad0130 |
| `histogram-period-s` | 1 (16) | Belongs in the default if every layout wants it |

For each: the rule in one sentence, which plan already owns it, and the size of the change. New work only where the owner picks it. A derived value has to be at least as fast as the typed one before the typed one goes.

## Code Samples & Guidance

```text
for layout in layouts, key in its keys:
    a = effective(explain(layout));  b = effective(explain(layout without key))
    same = values(a) == values(b)      # ignore the origin field and the layout's own hash
```

A script for step 2 belongs in the task's scratch folder, not in the repository. The test of step 1 stays.

## Files

`docs/reference/engines/radiance/SETTINGS.md` (new), `docs/reference/engines/radiance/LAYOUTS.md`, `layouts/radiance/README.md`, `engines/radiance/components/serving/README.md`, `layouts/radiance/test/*.yaml`, one test in `tools/tests/`.

## Validation

- Every key in the 34 layouts has a row; the test fails when one is removed from the page or a new one is added to a layout.
- Ten defaults picked over all groups, checked in the pinned source by the reviewer.
- For each removed value: `explain` before and after with equal effective values, and for values decided at load the rule in the engine. The PR holds the table.
- `bc-serve explain` passes for all layouts.

## Effort & Risk

S for each step. The risk is a value that looks like the default and is not on another card or model. Therefore the comparison is made per layout and never for a key as a whole.

## Standards

No model names or hand-picked constants in the engine. Production layouts change only on the owner's order.

## Acceptance Criteria

- One page answers for each key: what it does, what happens without it, when to set it. The other pages link to it.
- Test layouts state only what differs from the default or guards a measured choice.
- The owner has one table with the production values that could go and the numbers worth a rule. No production layout and no layout file was changed or deleted without the owner's word.

## Notes

2026-12-27: requested by the owner through bigcherry-1. Counts taken from main on that day.

## Change Log

- 2026-12-27T04:25:38.386805+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T14:01:30.130584+00:00 (updated-by): Updated: section:steps
