---
id: RUM77
order: 0
plan: patching-radiance-upstream
state: deprecated
created-at: '2026-12-24T18:45:15.560045+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
priority: P2
work: S
---

# Lent cache memory: measure the recall wait, then size the take-back by cost, and report the 2.13 change upstream

## Description

Follow-up to RUM76. RUM76 ships the fix (remove the whole-prompt reclaim at admission, back to 2.12.1's behaviour). This item asks whether anything better than 2.12.1 exists, and reports the upstream change.

Radiance 2.13.0 takes the KV memory lent to experts back for the whole prompt at admission, to avoid one device drain per recall. On qwen4-tp2-xtx-iq8r a 64,399-token prompt then staged 29.7 GiB a card against 7.1 GiB and read about 9 % slower. It also takes back about twice the need: grow_for records the shortfall as the new peak and recalls shortfall plus buffer, where the buffer is that peak (read from the code, not tested on its own).

RUM76 estimates the gain still on offer at a few per cent at most. It depends on the recall wait, which nobody has measured.

## Steps

1. Measure the wait of one recall on qwen4-tp2-xtx-iq8r and qwen4-r9700-iq4r, from step timing around recalls in one 64K prompt. Stop here if it is under 2 ms: 2.12.1's behaviour is then close to the best.
2. From the wait and the copy time of one step's worth, work out the best number of steps to take back at once (design below) and the gain it can give. Any gain beyond the spread of the runs is worth building; stop only if there is none.
3. Build it as an experiment patch that replaces the admission call, without the doubling. Measure against the RUM76 build.
4. Report the 2.13.0 change upstream. Draft after RUM76's R9700 and 256K runs; the owner approves and posts, or says to.
5. Keep, promote or drop on the result, and record it in RUM76's evidence.

## Detailed Solution & Technical Design

**Cost model.** A recall costs one wait W. Taking p steps' worth early costs copying about p/2 steps' worth of experts on average, at C each. The best p is the square root of 2 W / C. One step's worth on qwen4-tp2 is 10 MiB, under 1 ms on an XTX. With W of 5 to 15 ms, p is 4 to 6.

**Options.** (a) Take only the need at admission: smallest change, but the need of a long prompt still holds experts off the card for the whole prompt, so it only halves the loss. (b) Take p steps' worth at a time: the candidate. p comes from the measured W and C, not from a constant. (c) Decide per recall by measured cost: only if (b) wins on one layout and loses on another.

**Upstream report.** Symptom, the two causes (the early take-back, the doubled size), that removing the call restores the copy volume, our setup in general terms, and what was not measured. No names, paths or internal ids.

## Code Samples & Guidance



## Files

engines/radiance/patches (experiment patch), engines/radiance/recipes.toml, docs/evidence

## Validation

- qwen4-tp2-xtx-iq8r and qwen4-r9700-iq4r: 64K prompt faster than the RUM76 build by more than the spread of two starts each.
- 256K prompt on qwen4-tp2-xtx-iq8r: no slower.
- flashnext-r9700: no slower.
- One and eight clients: no slower; same replies with drafting off.
- A scheduler test for the size taken back at admission.

## Effort & Risk

Small. Likely outcome: no change, because the gain is small. The measurement and the upstream report are worth having either way.

## Standards



## Acceptance Criteria

The recall wait is measured once and recorded. Under 2 ms the item closes. Above it, the cause is fixed and shown against the build before. A report to upstream is written only if the owner asks.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../active/tuning-kernel-specialisation/KSR05.md), "Order across the plans".

2026-12-25. Reduced to what users can notice. One remaining step: 2121.3.0 against 2130.1.0 with four cold 64K prompts on qwen4-tp2-xtx-iq8r, and Glimmer on two cards with 8 clients; bigcherry-4, in its queue. No repeatable loss closes the item; a loss is traced to its cause. Steps 1 to 3 (a better size for the take-back) are dropped: RUM76 already equals 2.12.1. A report to upstream is written only if the owner asks.

2026-12-26. Owner, 26 December 2026: the work is about adding features, not about layouts. The comparison of 2121.3.0 with 2130.1.0 is dropped as a run of its own. The recall wait is read once from a start that is needed anyway; under 2 ms closes the item, more is treated as a fault to fix.

2026-12-27, closed as not needed. The one reading was to come from a card start made for RSC59. A start through bc-serve cannot give it: bc-serve does not pass the step-log variable on, and the engine log has no line for a recall. No start is made for it alone, so the wait of one recall stays unmeasured. Take it up again only if replies are seen to stall while lent cache memory comes back.

## Change Log

- 2026-12-24T18:45:15.560045+00:00 (created-by): Created by bigcherry-2
- 2026-12-24T18:45:26.968873+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-25T10:19:12.234805+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:52.437565+00:00 (state-transition): State: pending → deprecated
