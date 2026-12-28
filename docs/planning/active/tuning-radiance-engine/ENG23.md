---
id: ENG23
order: 12
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-27T01:31:25.428734+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P2
work: M
---

# Scheduler: shorter gaps between steps, and shorter pauses while a long prompt is read

## Description

**Later.** Set aside on 27 December 2026 as speed work, by the owner's order. Resume when the owner puts speed work back in the queue. Open, but nobody works on it now.

Since 28 December 2026 this item also holds, at the end of the notes: pauses during long prompts.

The owner asked for more work that can run side by side. Two code surveys on 27 December found two places where the cards stand idle while the host collects a step, commits it and builds the next one. Both are in upstream's engine, both reach every tensor-parallel layout, and neither has been measured.

- **A. The drain after every step.** With more than one card, the engine waits for all streams and gives the cards free after each step that has no next step queued behind it. The rule protects two engines that share cards. With one engine on the host it only costs time. One card alone does not do this.
- **B. No step ahead while a request waits.** With a request in the queue, the next step is issued early only if the batch is full and every running request is decoding. Otherwise the cards wait for the host.

## Steps

1. [ ] Card-free, for A: does the release at the top of the loop run anyway in our starts? It does when `broker_` is set and `kv.flex()` is true. If a bc-serve start of the four tensor-parallel production layouts always has that, the change does nothing by itself: say so and look at that condition first. Owner codex-rum64-212.
2. [ ] Measure the gap: one start of qwen27b-tp3-long-q8 at log level debug, no new build. The engine already prints the parts of a step every 128 steps. Owner bigcherry-4.
3. [ ] A: one patch, then an A B B A. Owner codex-rum64-212, cards bigcherry-4.
4. [ ] B: only if step 2 shows a gap in the steps that B would change. Design to bigcherry-3 first. Owner codex-rum64-212.

## Detailed Solution & Technical Design

**What the code does (2.13.0).** `core/engine.cpp`, after `collect_step` and again after the drafter's passes: `tp_lock && !ahead && (tp_cards.size() > 1 || tp_gate_contended(tp_cards))`, then `drain_streams()` and `tp_lock.reset()`. The first term is true for every tensor-parallel engine, so contention is never asked.

**A, the change.** Ask only `tp_gate_contended`. It is true when a second tensor-parallel engine shares a card, when someone wants to pause the cards, or when another engine waits at the gate. The lock is then kept across steps, as it already is on one card and across steps issued ahead. The release at the top of the loop stays: it covers media, resizing, a quiet request, a pause and another engine.

What has to be shown before it runs on cards:

- Nothing uses the drain as its fence. To check: staging buffers of ranks 1 and up, restored checkpoints and `import_hold_`, the counters read after a step, the LoRA epoch, cache tier copies and moves of experts. One card takes the same path without the drain, so look for state that only further ranks have.
- A pause of the cards on the loop's own thread is refused while the lock is held (`TpCardPause` logs an error and skips). List every such call between two steps and show that the lock is released before it.
- A failed or hanging step still ends the engine with a drain.
- `gpu_work_pending` stays true after a step that was not collected, and the top of the loop acts on it.

**Expected.** Prompts: VTP64 found about 5 ms a step of 2,048 rows between wall time and work on three cards, at most 0.6 % of the prompt. Decode: a sampled step waits for its end anyway, so only copies that outlast the step are saved. Small, but any repeatable gain ships.

**B, the change.** `Scheduler::step_next_locked` returns nothing when `waiting_` is not empty, unless the plan is decode only, holds every running request and is at `max_in_flight`. While a long prompt is read between decode steps, the held decode step leaves that request out, so the test fails. Let the step go ahead when no waiting request could be admitted at this commit anyway: held by the prompt governor, no room in the cache, or lower priority. The decision must come from the same predicate as admission, not a copy of it.

**Expected.** Recorded runs with eight 100K prompts issued 20 to 31 % of steps ahead, against 45 to 67 % with decode only. If the host needs 0.5 to 1.5 ms of a 35 to 60 ms step, these steps gain 1 to 4 %. That host time is an assumption until step 2.

**Step 2 in detail.** Load: eight clients that keep decoding, then two 32K prompts in turn while they decode, then one cold 32K prompt alone. For each phase report plan + begin + build + pre + commit, the number of steps issued ahead and not, and the number of steps with a queue. The parts are means over 128 steps of mixed kinds, so keep each phase long enough to fill several lines. The host time of steps that were already issued ahead is not a gap and is not counted.

## Code Samples & Guidance

```text
after collect_step and after the drafter's passes:
    if lock held and no step ahead and gate contended:
        drain all streams; release the lock          # as today
    else:
        keep the lock, keep gpu_work_pending as it is
top of loop, unchanged:
    if lock held and (media due, resize, quiet, contended, flexible cache):
        drain if work is pending; release
```

## Files

- one new patch on `core/engine.cpp` (A), one on `core/sched/scheduler.cpp` (B)
- host tests beside `tests/async_dma_guard_test.cpp` and `tests/sched_test.cpp`

## Validation

Without a card, A: a prompt of several steps drains once at its end, not once a step. A pause requested in the middle of a prompt is served at the next step. Two engines that share a card still release after every step. A failed drain still stops the engine. B: for every reason a request can wait, the step ahead gives the same batches as the step built after the commit. No waiting request starts later than today.

On cards: A B B A on qwen27b-tp3-long-q8 with step 2's load, then one pair each on glimmer15-tp2-xtx-iq8r and nemochonk-tp3-xtx. Same replies at one client, known answers right, no faults, a request after an idle minute, and a stop in the middle of a prompt. Time to the first token of a queued request is not longer.

## Effort & Risk

A is small in code. Its risk is a hidden use of the drain, which would show as wrong data or a fault on a second card, so the reading above comes before the build. B is medium: it touches admission order. Both change upstream lines, so each is a patch to carry until upstream has it. Offering them upstream needs the owner's approval.

## Standards



## Acceptance Criteria

- The gap between steps is measured for decode with and without a queue and for a long prompt.
- A and B are each shipped with an A B B A record that shows a repeatable gain and no loss, or closed with the figure that stopped them.
- Two engines on shared cards behave as before.

## Notes

2026-12-27. Owner: library work and patch reduction come before the speed plans. New work here starts after that; the order is in [KSR05](../../completed/tuning-kernel-specialisation/KSR05.md), "Order across the plans".


**A, step 1 done, 27 December: parked.** Our starts have one model each, so the engine does not already release a step early every time. The change would reach prompt chunks. It stops at the import of a saved checkpoint: a slot can be handed out again while an earlier transfer on another card is still using it, and nothing waits for that transfer. No fault was seen; the rule cannot be proven safe. The bound was 0.6 % of prompt time.

**B, narrowed.** Only the second or a later decode step while a waiting prompt is held back can be issued early. Every other reason for a full step can change what the step would do. No patch before step 2 shows a gap and how often this case occurs.

2026-12-27, deferred as speed work, by the owner's order: management, deployment and clean-up first.

## Taken over on 28 December 2026: pauses during long prompts (RUM68)

Same scheduler file and the same step times from the log. The rule, the pseudocode and the tests are on its page (design review of 23 December; the older target there is replaced).

- **Left:** from recorded step times take, for each layout, the decode step D, and for a prompt chunk its fixed cost o and its cost a row c. Two chunk sizes on one build are enough; step 2 above can record them. Only if o is below a quarter of D on a shipped layout: run the simulator, then a card run at 1, 4 and 8 clients.
- **The rule:** one setting, `mixed-step-target-ms: auto`, off by default. It picks the shortest pause whose cost stays within the share that `prefill-interleave` already gives to running replies. An explicit number wins.
- **Known:** a smaller chunk never finishes the prompt sooner; it only shortens the longest pause. Older Glimmer figures give o of about 0.2 s, five decode steps, and then the rule keeps today's way. The 95th percentile hides these pauses; compare tokens a second while the prompt is read, the longest pause and the first token.
- **Stop:** o above a quarter of D on every shipped layout. Then the table of o, c and D is the result.
- **Gates:** four clients keep their speed, eight gain over four, first token and prompt speed within the spread, nobody starves.
- **Resume:** running replies stall noticeably during long prompts, or this item starts.

## Change Log

- 2026-12-27T01:31:25.428734+00:00 (created-by): Created by bigcherry-3
- 2026-12-27T01:32:14.518161+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria
- 2026-12-27T12:20:52.858327+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:19:25.444228+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.896758+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-28T11:53:48.219626+00:00 (updated-by): Updated: order=12
