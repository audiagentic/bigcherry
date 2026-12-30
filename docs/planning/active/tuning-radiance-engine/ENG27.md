---
id: ENG27
order: 11
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-29T21:11:37.352321+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P2
---

# Draft from text already seen, without delaying the next step

## Description

Asked for by the owner on 30 December 2026 as a follow-up of [ENG22](../../completed/tuning-radiance-engine/ENG22.md). Plan only; no card work is queued.

When a model repeats text it has already seen (an edited file, a quoted passage), the next words can be copied from that text instead of being guessed by the drafter. Radiance has this (`draft-hybrid`), and our block-drafter layouts turn it off, because it made eight clients slower.

**In short.** The loss does not come from the copied words. It comes from waiting: a copied draft is only known after the last step has been read back, so the engine cannot send the next step ahead. This item keeps the copying and removes the wait.

## Steps

1. [ ] **How often it would help, card-free.** First replay done on 30 December, see "First replay"; the drafter's own acceptance on copied text is still missing. Replay stored replies of coding sessions through the existing matching rule: share of steps with a match of eight or more tokens, and how many copied words would have been right. Compare with the drafter's acceptance on the same kind of text. Stop here if the possible gain is inside the repeat spread.
2. [ ] Design check against the source: the hand-over of a short piece of source text to every card, below.
3. [ ] Engine patch, off by default. Scheduler and host tests.
4. [ ] One start of Qwen4 and one of the 27B, 1 and 8 clients, repeated and ordinary text: shipped setting, `draft-hybrid: on` as it is today, and the patch.
5. [ ] Output check, then one recommendation to the owner for each layout.

## Detailed Solution & Technical Design

### What was measured

Release 2.12 ([RUM64](../../../evidence/RUM64/README.md)), eight clients, easy text:

| Model | Copying on | Copying off |
|---|---:|---:|
| 27B | 557 tok/s | 696 tok/s |
| Qwen4 | 654 tok/s | 744 tok/s |
| Glimmer | 533 tok/s | 562 tok/s |

In the 27B run the copy was chosen 234 times and 137 steps could not be sent ahead. On NemoChonk, whose drafter works word by word, copying is 2 to 5 % faster alone and 1 to 3 % slower at eight clients.

One match in one conversation holds back the step for all of them (`Scheduler`, the check before `plan_next_`). That is why eight clients lose most.

### First replay

One long coding-agent session, 16,860 pieces written by the model, about 6.6 million tokens. Only totals were kept. The words were cut by a simple rule, not by the model's own tokenizer. The drafter's speed is a stated average (2.5 tokens a step with three drafts, 3.65 with seven) and is taken to be the same on copied text.

| | Matches of 8 tokens | Matches of 16 |
|---|---:|---:|
| Written text: part of the tokens that a copy covers | 24 % | 20 % |
| Commands and file edits: the same | 48 % | 36 % |
| Copied words that were right, of three | 2.4 | 2.8 |
| Tokens a step, written text, three drafts | +6 % | +7 % |
| Tokens a step, commands and edits, three drafts | +15 % | +13 % |
| The same with seven drafts | +20 % | +20 % |

**This is an upper limit.** The drafter also guesses copied text better than its average, and that part is not a gain. Longer matches give nearly the same with fewer wrong copies, so start at 16.

So step 1 does not stop the item. What decides now is the drafter's own acceptance inside copied passages. That needs one run with copied text on a card, in a start that takes place anyway.

### The idea

Inside a copied passage the next words are known for many steps ahead. Only one thing is open: how many of the last drafts were accepted. The cards know that themselves before the host does.

1. Before a step is sent, the host gives each card a short piece of the source text behind the match: enough for two full drafts.
2. After the step the card knows how many words were accepted and the one word the model added. If that word is also the next one in the source, the following words of the piece become the drafts.
3. If it is not, the passage has ended or changed, and the drafter's own proposal is used, as today. The drafter runs in every step anyway.
4. The next step is sent ahead in both cases. Nobody waits.

The first step of a new match still comes from the drafter. The match is found by the host when it reads the step back, and takes effect one step later.

The model still checks every draft, so the output rule is unchanged. All cards must choose the same source. Use the exchange of accepted words that ENG22 added; the choice is made from the first card's words.

### Limits

- A copied draft is at most as long as the drafter's block: three words for Qwen4, seven for the 27B and Glimmer.
- With `draft-short-from`, a copy may still use only the length of the current step. [ENG26](../../completed/tuning-radiance-engine/ENG26.md), closed without a gain on ordinary text, describes how to lift that, since copied text has a high acceptance.
- Flash-Next checks a tree of drafts, so it is left out. NemoChonk follows only if the block drafters gain.
- `draft-suffix`, a related setting of Radiance, also builds its step after the last one was read. It has the same wait.

### The setting others use (added 30 December)

A published two-card setup drafts from its own history with `draft-suffix: on` and reports 88 to 98 % correct words on repeated text. This item already lists that setting under Limits: it also waits for the last step to be read back, so it has the same cost with several clients. Two additions:

- In step 4, add one arm with `draft-suffix: on` for NemoChonk, whose drafter works word by word. It needs no code.
- If the patch works, `draft-suffix` should use the same path, so that both ways of finding repeated text stop delaying the next step.

## Code Samples & Guidance

```
host, when a match of 16 or more tokens exists for a conversation:
    piece = source[match_end + 1 : match_end + 1 + 2 * (L + 1)]
    send piece with the next step
card, after acceptance (a accepted drafts, word w added by the model):
    if all accepted drafts and w equal piece[0 .. a]:  drafts = piece[a+1 .. a+L]
    else:                                              drafts = the drafter's proposal
```

## Files

`core/sched/scheduler.cpp` (the hold-back before `plan_next_`), `core/sched/ngram.h`, `core/sched/advance.hip` and `advance.cpp` (`ADV_BTAKE`), `core/engine_draft.cpp`, one patch under `engines/radiance/patches/`, a replay script in `tools/lab/radiance/`.

## Validation

Card-free: with a known passage the chosen drafts are the source's words for every possible number of accepted drafts; a changed word falls back to the drafter in the same step; cancelled and reused places never see an old piece; three cards choose alike; no step is held back; off leaves every step unchanged.

On cards: ordinary text not slower than the shipped setting beyond the repeat spread at 1 and 8 clients, repeated text faster; the counters show copies in use and no held-back steps; the same output law as in ENG22.

## Effort & Risk

Medium: the replay is small; the patch is about 300 lines with tests and touches a small kernel on all three card types. Risks: the gain is small on ordinary chat; a wrong piece would only cost speed, since every draft is checked. No start on cards before the lead has seen the replay.

## Standards



## Acceptance Criteria

- [ ] It is known how often stored coding sessions copy text and what that could bring at most.
- [ ] Either a layout gains on repeated text and loses nowhere, or this item closes with the number that was too small.

## Notes

## Change Log

- 2026-12-29T21:11:37.352321+00:00 (created-by): Created by bigcherry-3
