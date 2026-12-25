---
id: RSC61
order: 0
plan: run-serving-configuration
state: in_progress
created-at: '2026-12-25T07:52:08.004930+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: M
---

# The RAM cache does not slow decode: the expert prefetch's queue and the cache's own queue

## Description

Owner: the RAM cache must run independently of other model activity. A slow start with it is a defect to fix, not a cost to accept.

Measured on qwen4-r9700-iq4r, release 2130.1.0, one client: in some starts the first two prompts run at about 17.3 ms a step instead of 11.3, first token 85 instead of 61 ms. After that the speed is normal. Of the starts whose first request was the server's own start-up request, 7 of 10 were slow with the RAM cache and none of 4 without it. The drafter window makes no difference.

### The cause, from the logs of all these starts

The slow phase is the time in which the engine's next-layer expert prefetch is active. It ends when the prefetch goes to rest.

- The prefetch (`core/runtime/xprefetch.cpp`) predicts each layer's experts on a compute queue of its own and judges itself every 2,048 predictions. It can rest at the third judgement at the earliest: 6,144 predictions, 39 a step, so about decode step 157, or 150 after the start-up request.
- Every slow start ends there. Prompts 1 and 2 had 147 steps together in one start: its third prompt still had a slow first token and then a normal speed, and the log line of the rest is in the third prompt. With 150 to 154 steps the rest is at the end of prompt 2. In three older starts the boundary falls inside prompt 2: predicted 14.7 ms on average, measured 14.1.
- The source describes the effect: each routed layer parks a barrier on the prefetch's queue. A compute queue on the same firmware pipe then starts every dispatch later. Which pipe a queue gets differs from start to start. It names this model on one card: 4 to 5 % slower with separate pipes, 40 % slower on a shared one.
- On this layout the prefetch has nothing to do: all 10,240 experts are on the card, and the steps used 0 of its copies.

The part of the RAM cache: it opens one more compute queue (`TierExec::device_init`), because the mover gives up its own with DMA copies. That an additional queue makes the shared pipe likely fits 7 of 10 against 0 of 4, but no run has switched it on and off yet.

Ruled out by `/stats` every 0.2 s: late filling of lent expert slots, expert moves, loans, tier drops. Recorded passes too: the same prompts give the same recordings in slow and normal starts. The slow starts write other text because drafting follows the step time.

### Which layouts

The prefetch exists only with one engine card (`cfg.tp == 1`) and experts in host memory.

| Layout | Prefetch | RAM cache |
|---|---|---|
| qwen4-r9700-iq4r | useless, rests after about 157 steps | off until fixed |
| flashnext-r9700 | useful, 42 % of its copies were used | off until fixed; 1 of 2 starts about 10 % slower at 4 and 8 clients |
| flashnext-4gpu | 7 to 9 copies in a whole run, rests | on |
| Two and three engine cards | none | not affected |

The prefetch wakes again every 8,192 passes and measures for up to 4,096 predictions, about 105 steps. A start with a shared pipe is therefore slow again for about 1 % of its steps, not only at the beginning.

## Steps

1. Test build: one environment switch, for the experiment only, never released. RAM cache on in all four arms, same devices, events and staging.
   - `lazy`: as today.
   - `none`: the cache copies on the compute stream, no extra queue. No copy waits for itself.
   - `idle`: copies as in `none`; the same queue opens where `lazy` opens it, gets one completed barrier and stays unused.
   - `noxp`: as `lazy`, but the expert prefetch is not opened.
   Log: queue ids and count, first packet and completion, issue and landing of each copy, time of each step, step and time of each rest and wake of the prefetch.
2. Card test on qwen4-r9700-iq4r (Validation, part A).
3. Fix 1 (prefetch), one PR. Codex reviews this plan before the code.
4. Fix 2 (the cache without its own queue), only when part A or the check of flashnext-r9700 with fix 1 shows that it is needed. Its design needs its own review.
5. Card test of the fixes (Validation, part B), start checks of flashnext-r9700 and flashnext-4gpu.
6. RSC59 trial 1 is judged again for the two layouts that are still off. Only then do they go to the owner.

## Detailed Solution & Technical Design

### What the arms tell

| Slow arms | Meaning | Next |
|---|---|---|
| `lazy` and `idle`; not `none`, not `noxp` | Prefetch and an extra open queue together | Fix 1; fix 2 for layouts whose prefetch is useful |
| `lazy` only | Prefetch together with copies on a second queue | The same |
| `lazy`, `none` and `idle`, not `noxp` | The prefetch alone; the cache only changed the odds | Fix 1; fix 2 does not help |
| `noxp` too | The prefetch is refuted | Stop and plan again |

### Fix 1: no prediction when there is nothing to fetch

- While every expert this card computes itself is on the card, the prefetch makes no prediction and puts nothing on its queue. The mover knows whether a unit is off the card; the prefetch reads it once a pass.
- When a unit leaves the card (the KV cache takes a lent slot back), it goes on with the next pass. Its judgement goes on too; see the rules below.
- Experts held by helper cards do not count as missing: the engine never copies them. Without this flashnext-4gpu would never meet the condition.
- No constant and no model name. The replies do not change: a prediction only moves bytes that are on the card already.
- It also saves the 4 to 5 % the source names for a prefetch without use on separate pipes.
- To look at while writing: a recorded pass contains the prefetch's calls (`tape_host`). The check belongs in `xp_predict_run`, beside the check for the rest, so a recording stays valid.

### Fix 2: the cache without its own queue

The cache does what the mover does on these cards: gather and scatter on the compute stream, the transfer by the DMA engine. Rules, from the source and codex's review:

- **Staging has an owner.** There is one staging area for each rank, used by every batch and both directions. `ring_ev_` fires after the index upload, before the scatter, so it does not protect it. A save holds the area until the DMA engine has read it, a restore until the last scatter has run.
- **Save:** gather, system release on the compute stream, DMA list, completion. Only then the host may verify or report the entry. If the area is still in use, the next gather is put off; no step waits for it.
- **Restore:** write back dirty lines of the staging area before the DMA list, wait for the list, acquire at system scope, then scatter. The reading step waits as today.
- **Completion on all ranks:** `ev_copy_` on the compute stream alone cannot report a save. It joins the DMA lists and any part that fell back to the compute stream, on every rank.
- **A list that is taken only in part** is finished on the compute stream with its completion words, as `Mover::dma_batch` does. A failure part way keeps blocks and staging in quarantine; they do not return to the pool.
- **Stop and drain** (`quiesce`, `quiesce_restore`, `close`) wait for the lists too, not only for a stream.
- **Other users stay as they are:** parcels, card-to-card transfer and calls without a compute stream (`engine_disagg.cpp`).
- `borrow_transfer_stream` refuses the compute stream on purpose. The new path is an explicit mode, not a loan.
- Where the mover keeps its own queue, the cache borrows it as now.

### Fix 1: rules from the review

- **The query:** whether an expert that this card computes itself is off the card, read before `run_step` in every pass, at the place in `engine.cpp` where the pool ranges are synchronized. It does not hang on `pool_ranges_epoch`: that does not change when an expert moves. A resident expert can keep its host slot, so an occupied host slot does not mean it is off the card. Helper-held experts are left out.
- **The gate** stands beside the check for the rest in `xp_predict_run`, behind the update of `last_layer` and the wait for the last pass (`tail_live`). The prefetch stays open and its calls stay in recorded passes.
- **Old work still ends:** `xp_mark_run` and `xp_step_run` go on, so pending requests are sent and patched table entries are restored.
- **Starting again clears nothing** (corrected; the first version cleared the rest and the judgement). Without predictions neither the call count nor the device counters move, so the snapshots stay valid. Passes go on being counted, so a rest runs out by itself. A rest that still runs was ordered from predictions made while experts were off the card. Clearing would do harm: where an expert leaves and returns more often than every 6,144 predictions, the prefetch would never be judged, never rest, and the slow state would be permanent.

## Code Samples & Guidance



## Files

- `core/runtime/xprefetch.cpp`, `core/runtime/xprefetch.h`, `core/place/mover.h` (fix 1, by patch)
- `core/runtime/tierexec.h`, `core/runtime/tierexec.cpp`, `core/engine_kv.cpp`, `core/engine_bringup.cpp` (fix 2)
- `core/place/mover.cpp` (model for the DMA path, no change)

## Validation

**A. Screen for the cause.** 8 starts each of `lazy`, `none`, `idle`, `noxp`, in blocks of four with the order shuffled inside each block, whole `gpu` lease, same power, same prompts, same cold state. Each start: wait for the start-up request, then 4 prompts of 256 tokens with one client, `/stats` and the queue list every 0.2 s.

- Slow is judged by absolute ms/step. Normal is the median of 4 starts with the RAM cache off on the same build, run between the blocks. Slow means more than 20 % above it. Drafts a step are reported, not required to be equal: drafting follows the step time.
- Counts for the cause: `noxp` 0 of 8 slow with `lazy` at least 4 of 8, and in every slow start the step at which the speed changes is the step at which the prefetch rests, within two steps.
- With fewer slow `lazy` starts, run 8 more of each arm that is compared. The start counts alone are a screen: 0 of 8 against 4 of 8 can be chance in about 1 of 25 cases. The match of the steps is the stronger part.
- In one slow `lazy` start: go on past 8,192 passes and look for the second slow phase.

**B. Fix 1.**

- 16 starts of qwen4-r9700-iq4r with the RAM cache, none slow. No prediction in the log while all experts are on the card.
- Decode at 1, 4 and 8 clients not below the release with the RAM cache off, spread of two runs.
- One run in which the KV cache takes slots back (a 54K prompt): the prefetch starts again and rests or stops as before.
- flashnext-r9700 with the RAM cache off: decode at 1, 4 and 8 clients and the share of used copies as in the release.
- flashnext-r9700 and flashnext-4gpu with the RAM cache, 6 and 4 starts, at 1, 4 and 8 clients, against the cache off. A slow start here calls for fix 2.

**C. Fix 2, if it is built.**

- The number of compute queues is the same with the cache on and off, from start to stop.
- Host tests: a delayed second rank, more entries than one batch, a restore directly after a save, a cancelled request, a list of which only the first part is taken, a failed list. Bytes are equal in each.
- Card: round-trip check of copied blocks on (`RADIANCE_DEBUG_TIER_VERIFY`) in a run with evictions and restores, no difference. Decode at 1, 4 and 8 clients equal to cache off, also while a 54K conversation is copied out. Longest pause between two tokens not above cache off. Return of a 35K and of the longest conversation as fast as in RSC59 trial 1.

**B, additions from the review.**

- Host test on one recorded pass: all experts on the card, then a lent slot is taken back, then all on the card again, with a table restore still pending at each change. No prediction in the first and last part, predictions in the middle, table entries equal to a run without the prefetch.
- `noxp` takes a queue away as well. The cause counts as confirmed only with the real gate: prefetch open, same placement, same number of queues, zero predictions while all experts are on the card, 16 starts none slow.

**B, additions from reading the draft.**

- Host test: an expert off the card and back on every pass, for 3 x 2,048 predictions with few used copies. The rest still comes.
- Report once the time of the query per pass on qwen4-r9700-iq4r, where it walks all experts. Above 50 us: keep a count instead.

**B, how the tests above are done.** The engine tests have no harness that runs the prefetch on a card, and one would be larger than the fix. This replaces the host test on a recorded pass.

- Host: pass count, gate, rest and judgement stand in one small piece that `xp_predict_run` itself calls. Cases: resident, recalled, resident; a change on every pass still reaches the rest; an expert leaves while a rest is running.
- Card: in the second pass in a row with the gate closed, no table restore and no request may be pending. The engine counts violations and logs them at the end. The check happens only in that second pass, so the engine also counts these: passes that are the second closed one after a pass that predicted. Required: at least 10 of them, and 0 violations, from alternating long and short prompts; the short ones must leave the gate closed for two passes or more. Prompts with known answers stay correct: an entry that is not restored would give wrong weights.
- Fewer than 10 checked second passes is not a pass. The number of closings alone proves nothing: with the gate opening again after one pass, nothing would have been checked.
- Two more host cases: a gate that closes for one pass at a time gives 0 checked passes; a request still pending in the second closed pass gives one violation. Loops in these tests have an upper limit, so a broken rule fails instead of hanging.

## Effort & Risk

Test build and fix 1 small. Fix 2 medium to large: a mistake in the order of compute stream and DMA engine corrupts cached conversations. It is built only when a measurement calls for it. Card time about one hour for part A.

## Standards



## Acceptance Criteria

- The cause is shown by switching the prefetch and the queue separately, not by timing alone.
- With the RAM cache on, no slow start and no decode loss at any load on qwen4-r9700-iq4r, flashnext-r9700 and flashnext-4gpu.
- The prefetch puts no work on the card when it has nothing to fetch.
- No model name and no tuned constant in the code.

## Notes

- Before the fix is written, look up how the DMA list path orders a copy behind a compute stream and what it does with a full ring. The mover's `dma_copy` is the model.
- Waiting on this item: switching on the RAM cache in further layouts (RSC59 trial 1).
- Not affected: the RAM cache in the shipped layouts stays as it is until the fix is measured there.
- Evidence so far is in the task scratch (`rsc59/trial1-verdict.md`, runs f and L); it moves to `docs/evidence` with the PR of the fix.

- Waiting on this item: the RAM cache in qwen4-r9700-iq4r and flashnext-r9700 (RSC59 trial 1). The layouts with two and three engine cards do not wait: they have no prefetch.
- Until the fix is measured the RAM cache in flashnext-4gpu stays as it is.
- Evidence so far is in the task scratch (`rsc59/trial1-verdict.md`, `rsc61/cause.md`, runs f, L and B); it moves to `docs/evidence` with the PR of the fix.

- Fix 1 has codex's GO (25 December). bigcherry-4 writes it, since it holds the test build and the same code; it goes on while the starts of part A wait for the card. The PR waits for part A and for the card run of part B.
- The logs show when the slow phase ends. They do not show by themselves that two queues share a pipe; that part rests on the engine's own description until the arms have run.

2026-12-25. One remaining step: the card runs, part A and then part B with fix 1 (rad0140, approved by both reviewers), then merge; bigcherry-4. Fix 2 is built only if part B shows a slow start.

## Change Log

- 2026-12-25T07:52:08.004930+00:00 (created-by): Created by agent
- 2026-12-25T09:15:50.902996+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-25T09:19:25.825768+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T09:20:42.952431+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- 2026-12-25T09:25:28.215125+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T09:25:28.350276+00:00 (updated-by): Updated: section:validation
- 2026-12-25T09:26:08.857375+00:00 (updated-by): Updated: section:validation
- 2026-12-25T10:19:11.859638+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.981614+00:00 (state-transition): State: pending → in_progress
