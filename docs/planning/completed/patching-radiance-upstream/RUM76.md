---
id: RUM76
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-24T17:12:14.784626+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P0
work: S
---

# Radiance 2.13 long prompts: do not take lent cache memory back for the whole prompt at once

## Description

Release 2130.0.0 reads long prompts more slowly than 2121 on layouts that keep part of their experts in host memory.

| Layout, 64K prompt | 2.12.1 | 2.13.0 | Experts copied to a card during the run |
|---|---:|---:|---|
| qwen4-tp2-xtx-iq8r | 11.97, 11.99 s | 13.07, 13.10, 13.09 s | 7.1 GiB, now 29.7 |
| qwen4-r9700-iq4r | 7.40, 7.39 s | 7.73 s | 2.6 GiB, now 13.7 |
| flashnext-r9700 | 208 s | 188 s (one start each) | not compared |

One client on qwen4-tp2-xtx-iq8r also replies about 2 % more slowly after such a prompt (254 tok/s, now 249 to 250). Probably the same cause; the fix must show it.

**Cause: a change in upstream 2.13, not in our patches.** Cache memory that no conversation uses is lent to experts. When a prompt needs it, the experts go back to host memory and are copied to the card again in every prompt step.

1. 2.12.1 took back about two prompt steps' worth at a time. 2.13 takes back the need of the whole prompt when it is admitted (`Scheduler`, new call to `KVManager::prereclaim`).
2. It takes back about twice the need. `grow_for` first stores the shortfall as the new peak and then recalls the shortfall plus the buffer, and the buffer is that peak.
3. `Engine::loan_tick` no longer lends more while a prompt runs, so the excess stays unused until the prompt ends.

Upstream's reason: each recall waits for the cards to finish their work. For a prompt of 31 steps this costs less than the extra copying.

Size check: 64,399 tokens need 317 MiB of cache a card, or 104 experts; twice that is 208. Measured are 242 more experts copied in each step. Most of the loss is explained by this, not all of it.

**It grows with the prompt.** Both the experts lost and the steps that copy them grow with the length, so the cost grows with the square until nothing is lent any more. Prompts of 128K and more are hit harder. Not measured.

**Which layouts:** those that lend cache memory to experts kept in host memory: qwen4-tp2-xtx-iq8r, qwen4-r9700-iq4r, flashnext-r9700, and by its settings probably qwen4-tp2-xtx-iq4r. Hardly flashnext-4gpu (77 MiB lent; same times measured) and flashnext-tp2xtx (9 to 78 MiB). Not Glimmer and NemoChonk, whose experts are all on the cards, nor the dense 27B.

## Steps

1. Arm B: a patch that removes the call at admission. Arm A: B, and the old condition in `loan_tick`. bigcherry-2 builds and runs, B first.
2. Ship the smaller one that gives 2.12.1's copies and times.
3. Release with the fix, then Gate E for it.
4. Later, only if worth it: take back four steps' worth at a time (see design).

## Detailed Solution & Technical Design

**The fix.** New patch in the 2.13 production set. `KVManager::prereclaim` itself stays, unused, so the next bump has one edit to carry (two for arm A). `kDmaBehindMax` (512 to 2,048 in 2.13) is left alone: it does not change what is copied and may be the gain on flashnext-r9700.

**Choice of arm.** The number of experts copied hardly varies between starts of one build (2,368 to 2,384 and 9,979 to 9,996), so one start decides whether the cause is removed: about 2,370 a rank is right. Two starts decide the time.

**flashnext-r9700** was faster on 2.13. If the fix loses that, the call helps where nearly all experts are in host memory anyway. Then the rule must weigh both sides instead of a switch by layout: take back early only if the extra copying (units taken early x unit size / link speed, for each remaining step) is smaller than the waits it saves.

**Possible gain beyond 2.12.1.** A recall costs one wait; taking back p steps' worth early costs copying p/2 steps' worth on average. The best p is the square root of twice the wait over the copy time of one step's worth. One step's worth is 10 MiB, under 1 ms on an XTX. The wait is not measured. With 5 to 15 ms, p is 4 to 6 steps and the gain a few per cent at most. Measure the wait first.

**Upstream.** The double recall is a plain mistake in upstream's change and could be reported. That needs the owner's approval.

## Code Samples & Guidance

```text
# scheduler.cpp, after a successful admission: remove (arm B)
if running_.empty() and n_computed + want < target and can_ever_fit(target): prereclaim(id, target)

# engine.cpp loan_tick: 2.12.1's condition (arm A)
if spare < cur or spare >= cur + chunk: offer = spare
```

## Files

engines/radiance/patches (new patch), engines/radiance/recipes.toml, tools/tests/patch

## Validation

- CPU test: a lone prompt of many steps with lent memory takes back no more at admission than 2.12.1 did, and the whole prompt is still read.
- Upstream's scheduler and cache tests pass.
- qwen4-tp2-xtx-iq8r: about 2,370 experts copied a rank; 64K prompt at most 12.0 s in two starts; one client at 254 tok/s; eight clients no slower.
- qwen4-r9700-iq4r: 64K prompt at 7.4 s.
- flashnext-r9700: no slower than 2.13.0 without the fix, two starts each.
- One 256K prompt on qwen4-tp2-xtx-iq8r, 2.12.1 against the fix.
- Replies of one client equal to 2.13.0's.

## Effort & Risk

Small patch. Low risk: it restores the behaviour that ran in 2121.

## Standards



## Acceptance Criteria

No layout reads a long prompt or replies more slowly than on 2121, and the fix is in a release.

## Notes

2026-12-25: found by bigcherry-4's comparison; cause found separately by bigcherry-2 and bigcherry-3. Release 2130.0.0 (24 December, 16:57 UTC) has the fault. Data: task folder glm-limits/rum73.

2026-12-25, closed. The fix is `rad0136` (#3768), in release 2130.1.0. A 256K prompt on qwen4-tp2-xtx-iq8r fell from 63 to 51 s; the experts copied again equal 2.12.1. Evidence: docs/evidence/2026-12-25-rum76-prefill-loan-return. Not fully met: the 64K prompt there is still about 2 % slower than 2.12.1 (12.2 against 12.0 s), from a second cause. That comparison is the one remaining step of RUM77. Step 4 (four steps' worth at a time) is dropped.

## Change Log

- 2026-12-24T17:12:14.784626+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T17:12:48.717583+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T10:19:10.270223+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.418234+00:00 (state-transition): State: pending → completed
