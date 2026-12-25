---
id: RSC61
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-25T07:52:08.004930+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: M
---

# The RAM cache copies without its own compute queue, so it cannot slow decode

## Description

Owner: the RAM cache must run independently of other model activity. A slow start with it is a defect to fix, not a cost to accept.

Measured on qwen4-r9700-iq4r, release 2130.1.0, RAM cache on, one client: in some starts the first two prompts run at about 17.3 ms a step instead of 11.3, first token 85 instead of 61 ms. From the third prompt on the speed is normal for the rest of the run.

| Starts whose first request was the server's own start-up request | Slow |
|---|---:|
| RAM cache on | 7 of 9 |
| RAM cache off | 0 of 4 |

The drafter window makes no difference (1 slow start of 2 with it).

### What is ruled out

`/stats` was read every 0.2 s in two slow starts:

- Late filling of the lent expert slots: all 10,240 experts were on the card before the first prompt and stayed there.
- Expert moves, loans, tier drops: no counter changes when the slow phase ends.
- A lasting effect of the cache's copies: they go on after every prompt, also the fast ones, and a 54K prompt later did not bring the slow phase back.

### The suspect, not proven

A new compute queue appears on the card in the first prompt and stays. It is the cache's own:

- With DMA copies the expert mover gives up its queue and shares the compute stream (`Mover::bind_compute_stream`). Bring-up then has none to lend the cache (`engine_kv.cpp`, `engine_bringup.cpp`).
- `TierExec::device_init` therefore opens one at the first copy, while the card computes.
- The engine source records the price of a bad placement: a queue parked on a barrier delays every dispatch of a busy queue on the same pipe, and two lanes on one pipe of an R9700 run about 50 % slower. We see 53 %.

Open: the slow phase ends exactly between the second and the third prompt while the queue stays. No normal start with the cache on was sampled, so it is not known whether the queue opens at another moment there.

Every card with DMA copies takes this path, so the other layouts with a RAM cache open the same queue. They showed no slow start in the few starts made.

## Steps

1. Test build: one environment switch in the tier code, for the experiment only, never released. The RAM cache is on in all four arms, with the same devices, events and staging.
   - `lazy`: as today, the cache copies on its own queue, opened at the first copy.
   - `none`: the cache copies on the compute stream, no extra queue. The compute stream is set explicitly as not owned (`borrow_transfer_stream` may refuse it), and no copy may wait for itself.
   - `idle`: copies as in `none`; in addition the same queue opens at the point where `lazy` opens it, gets one barrier that completes, and stays open unused.
   - `early`: as `lazy`, but the queue opens at the end of bring-up, before the server is ready.
   Log: queue id and whether it is new or reused from the pool, time of its creation, of its first packet and of that packet's completion, number of open queues, issue and landing of each copy, and each step's time relative to the creation, the start-up request included.
2. Card test on qwen4-r9700-iq4r (Validation, part A).
3. By its result, one PR with the fix (Detailed solution). Codex reviews this plan again before the fix is written; code review by the planner.
4. Card test of the fix (Validation, part B), then the start check of the other RAM cache layouts.
5. RSC59 trial 1 is judged again on the fixed build for the layouts that are still off (qwen4-r9700-iq4r, flashnext-r9700). Only then do they go to the owner.

## Detailed Solution & Technical Design

### What the arms tell

`lazy` against `none` changes two things: the queue exists, and the copies run in another order beside the step. So this pair alone implicates the path, not the queue. `idle` separates them.

| Slow arms | Meaning | Next |
|---|---|---|
| `lazy` and `idle`, not `none` | An open queue is enough | Fix below |
| `lazy` only | Copies on a second queue, not the queue itself | Fix below; it removes both |
| `lazy`, `none` and `idle` | The queue is refuted | No fix is built; compare the copy times with the slow steps and plan again |
| `none` and `idle`, not `lazy` | Copies on the compute stream cost more | Plan again |

`early` tells whether the moment of creation matters. If it is clean while `lazy` is slow, opening the queue at a fixed place in bring-up is the second choice, because the firmware still decides which pipe it gets.

### The fix: no queue of its own

The cache does what the mover already does on these cards:

- Copy out: the gather runs on the compute stream, behind the step that wrote the blocks; the transfer from staging to RAM goes to the DMA engine; the entry counts as saved when the DMA list has completed.
- Restore: the transfer goes to the DMA engine, the scatter runs on the compute stream behind it. The step that reads the blocks already waits for that today.
- The staging area is reused only after its DMA list has completed. The existing ring events carry this.
- No barrier waits on the compute stream for a copy out, so a step never waits for one.
- Keep the rule when copies may be planned (`Scheduler::next_step_held`): beside prompt rows or in an idle engine, not beside pure decode.
- If the DMA path refuses a list, the transfer runs on the compute stream, as in the mover.
- Where the mover keeps its own queue, nothing changes: the cache borrows it as now.

`none` in the test build puts the transfer itself on the compute stream. It is a probe, not the fix.

## Code Samples & Guidance



## Files

- `core/runtime/tierexec.h`, `core/runtime/tierexec.cpp` (engine source, by patch)
- `core/engine_kv.cpp`, `core/engine_bringup.cpp` (which stream the cache gets)
- `core/place/mover.cpp` (the DMA copy path to reuse, no change of behaviour)

## Validation

**A. Screen for the cause.** 8 starts each of `lazy`, `none`, `idle`, `early`, in blocks of four with the order shuffled inside each block, whole `gpu` lease, same power, same prompts, same cold state. Each start: wait for the start-up request, then 4 prompts of 256 tokens with one client, `/stats` and the queue list every 0.2 s.

- Slow is judged by absolute ms/step, not by the start's own third prompt, which can be slow too. Normal is the median of 4 starts with the RAM cache off on the same build, run between the blocks. A prompt is slow at more than 20 % above it. Report which prompts of a start are slow, and starts that stay slow.
- Prompts, cached tokens and drafts a step must be equal between the arms; otherwise the start is repeated.
- The path is implicated when `lazy` has at least 4 of 8 slow starts and `none` 0 of 8. With fewer slow `lazy` starts, run 8 more of each arm that is compared.
- This is a screen, not a proof: 0 of 8 against 4 of 8 can still be chance in about 1 of 25 cases. The confirmation is part B with the fix.
- Compare the creation time and the queue's origin (new or reused) in slow and normal `lazy` starts.

**B. The fix.**

- 16 starts with the RAM cache, none slow by the same measure. At the rate seen so far (7 of 9) that cannot be chance.
- The number of compute queues is the same with the cache on and off, from start to stop.
- Decode at 1, 4 and 8 clients equal to cache off within the spread of two runs, at equal drafts, also while a finished 54K conversation is being copied out.
- Longest pause between two tokens during that copy not above cache off.
- Return of a 35K and of the longest conversation as fast as in RSC59 trial 1, same reply as without eviction.
- Round-trip check of copied blocks on (`RADIANCE_DEBUG_TIER_VERIFY`), no difference, in one run with evictions and restores.
- Start check with 4 starts each: qwen4-tp2-xtx-iq8r, qwen4-tp2-xtx-iq4r, flashnext-r9700, qwen27b-tp3-long-q8-bf16, and the shipped layouts with a RAM cache. flashnext-r9700 also at 4 and 8 clients, where one of its two starts with the RAM cache was about 10 % slower.

## Effort & Risk

Test build small. The fix is medium: ordering between compute stream and DMA engine is where a mistake corrupts cached conversations, hence the round-trip check. Card time about one hour for part A.

## Standards



## Acceptance Criteria

- The cause is shown by switching the queue and the copies separately, and confirmed by the fix, not by timing alone.
- With the RAM cache on, no slow start and no decode loss at any load.
- The cache opens no compute queue while the server answers.
- No model name and no tuned constant in the code.

## Notes

- Before the fix is written, look up how the DMA list path orders a copy behind a compute stream and what it does with a full ring. The mover's `dma_copy` is the model.
- Waiting on this item: switching on the RAM cache in further layouts (RSC59 trial 1).
- Not affected: the RAM cache in the shipped layouts stays as it is until the fix is measured there.
- Evidence so far is in the task scratch (`rsc59/trial1-verdict.md`, runs f and L); it moves to `docs/evidence` with the PR of the fix.

## Change Log

- 2026-12-25T07:52:08.004930+00:00 (created-by): Created by agent
- 2026-12-25T09:15:50.902996+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
