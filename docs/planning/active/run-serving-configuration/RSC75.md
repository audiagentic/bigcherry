---
id: RSC75
order: 0
plan: run-serving-configuration
state: pending
created-at: '2027-01-02T17:11:02.967050+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-3
work: S
priority: P3
---

# End a reasoning block that repeats itself word for word

## Description

Plan only, from reading a community fork (Radiance Omni, commit 80c631ccf, Apache 2.0). Nothing of it was run. No download needed.

A model can get stuck in its reasoning and write the same passage again and again until the token limit. The fork watches for an exact repeat inside the reasoning block only, closes the block, and lets the answer follow.

**Expected gain: no speed.** It saves the tokens and the time of a stuck reply, and gives an answer instead of none. We have no record of how often this happens to us, so step 1 counts it. The fork reports 0 false alarms in 180 replies and 0.1 % less speed with four clients.

**What 2.14.0 has:** a fixed limit on reasoning tokens (`thinking-token-budget`, and bounds for each effort level) and penalties on repeats (`dry-*`). It has nothing that notices a loop. A limit also cuts long reasoning that is going well.

## Steps

1. [ ] **Count, no cards.** Search the saved outputs of our standard tests for reasoning that repeats the same long passage back to back. Do not use private conversations.
2. [ ] **None found: close the item.** Anyone who needs protection can set `thinking-token-budget`.
3. [ ] Otherwise build the exact-repeat check only, **off by default**, as a setting of the layout. Run it over the saved outputs first: every loop found, no other reply touched.
4. [ ] One start of the layout concerned, with and without: same answers where there is no loop, and the speed with four clients.

## Detailed Solution & Technical Design

Take the exact repeat only. Leave out the fork's other parts: the check for low variety, which judges style and can stop good work, the forced end near the token limit, and everything that steers the model.

The fork uses fixed numbers (a passage of 48 tokens three times, or 32 tokens four times, within 1,536 tokens). We do not put hand-picked numbers in the engine, so length and count are values of the setting, chosen from step 1.

Closing the block uses the way that `thinking-token-budget` already has, so drafted tokens after that point are dropped and the cache stays right. This changes what the model writes. That is why it is off unless a layout asks for it.

## Code Samples & Guidance



## Files

- a small component with its test, and one hook where `thinking-token-budget` is applied; only after step 2

## Validation

- Saved loops are found; saved normal replies are never touched, including code and tables copied inside the reasoning.
- With the setting off, the output and the program are unchanged.

## Effort & Risk

Small. Risk: a false alarm cuts good reasoning short.

## Standards



## Acceptance Criteria

- [ ] The count from step 1 is recorded, and the item is closed or built on it.

## Notes



## Change Log

- 2027-01-02T17:11:02.967050+00:00 (created-by): Created by bigcherry-3
- 2027-01-02T17:11:52.017830+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
