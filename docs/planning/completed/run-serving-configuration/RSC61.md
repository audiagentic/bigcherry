---
id: RSC61
order: 0
plan: run-serving-configuration
state: completed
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

### Fix 1, second version: closed passes count toward the rest (26 December)

**What the card runs showed on qwen4-r9700-iq4r** (release 2130.1.0 against fix 1, 256-token prompts). At 4 and 8 clients the number of drafts a step differs from run to run, and a wider step takes longer. So the step time is compared after removing the part that the drafts explain (straight line through the release runs, 0.32 and 0.24 ms for each draft):

| Arm | 4 clients | 8 clients | Runs of the bench |
|---|---:|---:|---:|
| release, RAM cache off | +0.5 % | -0.2 % | 12 |
| release, RAM cache on | -1.0 % | +0.4 % | 6 |
| fix 1, RAM cache off | +0.2 % | -0.5 % | 6 |
| **fix 1, RAM cache on** | **+4.9 %** | +1.0 % | 12 |

The slow starts are gone (0 of 16). But with the cache on, fix 1 loses about 5 % at 4 clients.

**Why.** In the release the prefetch predicts through its first three windows (about 157 passes), finds that nothing was used, and rests for 8,192 passes. All later load runs without it. Fix 1 makes no prediction while everything is on the card, and only predictions fill a window. So the prefetch is never judged and never rests. At 4 and 8 clients a few lent slots are taken back, a few experts are off the card, and the prefetch works at every layer of every pass: 50 to 72 copies a run, about one in four used. With the cache's own queue open, that is the slow state of this item again. With the cache off the same predictions cost nothing measurable. The part played by the queue is an inference from the four arms; it was not measured alone at this load.

**Change.** Every routed layer counts toward the window, also when the gate is closed. A closed layer counts as a prediction of which nothing was used.

- The rest then comes at the same pass as in the release. The result is the release without the useless predictions.
- A window without any prediction puts nothing on the prefetch's queue, not even the copy of the counters. It is judged with the counters already in host memory.
- Where experts are always off the card (flashnext-r9700) or the gate stays open, nothing changes against the release.
- When a rest ends and the gate is closed, there is no second slow phase as in the release. When it is open, two windows are judged as today.
- Known and accepted: after a rest, experts that leave the card are not prefetched until it ends. The release does the same.

```cpp
// xprefetch.h, XpPayoff
int64_t calls = 0;          // routed layers asked while not resting, predicted or not
int64_t made = 0;           // predictions in this window

// after gate(): `predicted` = a prediction was made for this layer. True when the window is full.
bool asked(bool predict) {
    if (predict) { predicted = true; ++made; }
    return ++calls % kXpWindow == 0;
}

// xprefetch.cpp, xp_predict_run
const bool resting = x.passes < x.rest_until;          // read after gate(), which counts the pass
if (!open) {                                           // gate() returned false
    if (!resting && x.asked(false)) xp_judge(x);
    return RAD_OK;
}
... predict ...
if (x.asked(true)) xp_judge(x);

// xp_judge: the verdict as today, then
const bool copy = x.made > 0;
x.made = 0;
if (!copy) x.have_snap = true;                         // the counters did not move; stats_h starts at zero
else if (rad_memcpy_async(x.stats_h, x.stats, ...) >= 0) x.have_snap = true;
```

Check while writing: `stats_h` is zeroed when it is allocated. The rest's log line says 'routed layers' in place of 'predictions'. `predicted_one()` goes away.

This replaces the rule below that a closed gate leaves the judgement alone. The rules on pending work, restored table entries and the query stay.

### Results of part A and B so far

- **Cause (part A, 36 starts):** `lazy` 5 of 8 slow, `idle` 6 of 8, `none` 0 of 8, `noxp` 0 of 8, cache off 0 of 4. In all 11 slow starts the step time begins to fall within two steps after the prefetch rests, where that can be seen. So: the prefetch together with one more open queue. The look past 8,192 passes was not done.
- **Closed gate (part B):** 34 checked second closed passes over 23 starts, 0 violations. One start cannot give 10: the prefetch is judged and rests first. A closing after a recall straight after a predicting pass is shown on the host only.
- **Query:** 8.6 to 13 us a pass. No count needed.
- **flashnext-r9700 and flashnext-4gpu:** no slow start with the cache on, the same share of used copies.

### Fix 2, small version: the cache copies on the compute stream (26 December, after card run D)

**Run D** (`qwen4-r9700-iq4r`, straight at 4 clients, step time at the same number of drafts, against the cache off): own queue with prefetch +3.8 to +4.4 %, copies on the compute stream 0.0 to +0.7 %, own queue without prefetch -0.7 to -0.4 %. So the cache's queue together with the prefetch costs the time, and the arm that copies on the compute stream does not.

That arm is therefore the fix. The version above, with gather on the compute stream and the transfer by the DMA engine, is **parked**: it removes a cost that is not there and carries most of the risk (staging owner, completion words, lists taken in part).

**What it costs.** A copy on the compute stream holds up the next step for the time of the transfer. Every token is copied once.

| | Qwen4 | Flash-Next |
|---|---:|---:|
| KV a token (entry size / 4 tokens, from the logs) | 10.7 KiB | 13.9 KiB |
| Transfer at about 6.5 GB/s (R9700, PCIe 4.0 x4) | 1.7 us | 2.2 us |
| Share of the time at 1,000 new tokens a second | 0.2 % | 0.2 % |

The step after a finished long conversation would wait longer: a copy pass is four batches of 16 MiB, about 10 ms. In this mode a pass is **one** batch, about 2.6 ms, and the next one follows after a step. A conversation of 100,000 tokens (1 GB) is then copied in about 65 passes. The link rate is an estimate; run E measures it.

A restore changes little: the step that reads the blocks waits for them today as well.

**When it applies.** On a rank whose mover shares the compute stream and whose expert prefetch is open, with no handoff between engines. Everywhere else the cache keeps its queue: tensor-parallel ranks have no prefetch, so four of the five production layouts do not change. `flashnext-4gpu` does change and has its own check in run E.

**Rules**

- Decided once at start, after the prefetch has been opened and before the first copy. No option, no model name; one start line says which stream the copies use.
- Never with a handoff pool or a transfer between engines: there another thread issues copies (`compute_ev`), and only the engine's own thread may use the compute stream.
- On the same stream no event is recorded and waited for; stream order is enough. `issue_restore` already has that case, `enqueue_copy` gets it.
- `ev_copy_` keeps its system-scope release, so the host may read the slot when the event is done.
- `close()` runs before the context gives up its stream, and does not destroy it.
- If the prefetch cannot open, the cache opens its own queue as today.

```cpp
// tierexec.h
// BC_RSC61: copies go on the step's own stream. For a card where a further queue slows the expert prefetch.
bool use_compute_stream(RadStream compute) {
    if (!enabled_ || !entry_bytes_ || shared_ || stream_ || own_stream_ || !compute) return false;
    shared_ = compute;                    // device_init() takes it and does not own it
    return true;
}

// tierexec.cpp, enqueue_copy: in place of the record and the wait
if (compute_ev)            { wait(stream_, compute_ev); }
else if (compute != stream_) { record(ev_compute_, compute); wait(stream_, ev_compute_); }

// engine_bringup.cpp, directly after the loop that opens the prefetch
bool on_step = pump_ != nullptr && cfg_.handoff_pool_mib == 0 && !p2p_handoff_configured();
for (auto& r : ranks_) on_step = on_step && r->mover.shares_compute_stream() && r->ctx.xp_on();
if (on_step) {
    for (auto& r : ranks_) CHECK(r->tierx.use_compute_stream(r->ctx.stream()));
    pump_->max_copy = max_batch;          // one batch a pass: the next step waits for it
    RAD_INFO("kv tiers: copies go on the step's stream, %s a pass, so the expert prefetch keeps its queue to itself");
}
```

Check while writing: the place where the prefetch opens against the first possible copy; whether `rad_memcpy_list_async` on the compute stream refuses while a pass is recorded; that no other user holds `transfer stream != compute stream` (parcels, `copy_d2h_async`, `drain_tier_streams`).

Patch: the next free number after rad0142, an experiment until run E.

**Correction to fix 2, small version (review of #3806).** The small batch holds only for the copy that runs beside a step. `flush_copies` also takes `pump_->max_copy` and stops after 64 rounds; with one batch a round it would land 1 GiB a call instead of 4, and an eviction that waits for its copies makes one call. So `max_copy` stays, and the tick's `plan_writeback` takes a second number, `max_beside`: one batch on the step's stream, `max_copy` elsewhere. `close()` runs before the context gives up the compute stream (`engine.cpp`, teardown), which the rules above require and the sketch left out.

**Second correction to fix 2, small version (codex).** The rule 'on the same stream no event is recorded and waited for' is wrong for a restore. `issue_restore` ends with a record of `ev_restore_` and a wait of the compute stream on it. The record stays in every case, because `quiesce_restore` waits for it on the host. Only the wait is left out when the compute stream is the copy stream. If the record fails, the host fence stays as today.

```cpp
if (rad_event_record(ev_restore_, stream_) != RAD_OK ||
    (compute != stream_ && rad_event_wait(compute, ev_restore_) != RAD_OK)) {
    const int fence = rad_stream_sync(stream_);   // as today
    ...
}
```

The wait does no harm on one stream (it follows its own record), but it is one more packet before the step that reads the blocks. Test: a restore on the step's stream, then `quiesce_restore` returns OK and the bytes are there.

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

**B2. Second version of fix 1.**

Host, on the engine's own bookkeeping (`XpPayoff`):

| Case | Expected |
|---|---|
| Everything on the card from the start | 0 predictions, 0 counter copies; the rest begins at the same pass as with the old code and no copy used |
| Experts leave during that rest | no prediction until it ends, then two judged windows |
| Rest ends with the gate closed | 0 predictions; the next rest comes after two windows |
| A window with a few predictions, few used | judged as in the release, rest |
| Gate always open | the same sequence of predictions, judgements and rests as the old code, step by step, for used shares of 0, 25 and 50 % |
| Gate changes on every pass | the rest comes, not later than with the gate always open |
| Short closed phase, then open, then closed | predictions only in the middle; table entries and requests as in the tests so far |

Card, qwen4-r9700-iq4r, one lease of about 25 minutes, 256-token prompts:

1. 8 starts with the cache on, 4 short prompts each: none slow; the log shows the rest and 0 to a few predictions.
2. 4 clients, then 8, five repeats each, in the order: release off, new on, new on, release off, release on, new on, new on, release on. Compare step time after removing the drafts' part, as in the table of the design. **Pass:** the mean of `new on` is at most 1.5 % above the mean of the release runs at both loads. Give tok/s beside it.
3. No violation in any start. The closing code does not change, so the 34 checked passes count.

flashnext-r9700 and flashnext-4gpu: one start each with the cache on at 1, 4 and 8 clients, the same share of used copies and no slow start. Their gate is open or their rest as before, so the earlier starts count for the rest.

If `new on` is still slower at 4 clients, the cause is not the prefetch alone: stop, and fix 2 (the cache without its own queue) is next.

**Results of B2 and B3 (26 December): the second version is accepted for merge.** Eight short starts, none slow. Step time at the same number of drafts, second version with the RAM cache against the release with the RAM cache: between -0.5 and +0.5 % at 4 clients and between -1.4 and -0.1 % at 8, in both orders of load and for both slopes. flashnext-r9700 and flashnext-4gpu as in the release. No closed pass had work pending.

B2 counts as well. Its load starts began at 4 clients, and there no arm rests, the release included: passes wider than 16 rows predict nothing and are not counted. The change does run there (the gate opens and closes, 58 to 127 copies), so its numbers are used and not set aside.

**What B2 shows about the RAM cache itself.** When the load begins at 4 clients, the RAM cache costs about 4 % step time at 4 clients (release +4.1 %, second version +3.6 % against the cache off; both starts of each cache arm lie above both starts without it). At 8 clients about 1 % or nothing. When one client comes first, the prefetch rests before the load and the cost is gone (B3: +0.4 and +0.1 %). So the RAM cache stays off in `qwen4-r9700-iq4r` and `flashnext-r9700`. This is a second loss, not repaired by fix 1.

**D. Which part costs it.** Card run with the test build of part A, `qwen4-r9700-iq4r`, 256-token prompts, straight at 4 clients, five repeats, order: `off`, `lazy`, `none`, `noxp`, `noxp`, `none`, `lazy`, `off`. About 20 minutes. Step time at the same number of drafts, against `off`:

| Result | Next |
|---|---|
| `lazy` slow, `none` and `noxp` not | the extra queue together with the prefetch: build fix 2 |
| `noxp` not, `none` slow | the prefetch with the cache's lent slots, not the queue: fix 2 does not help; plan again |
| all three slow | the cache itself: plan again |
| no arm above 1.5 % | the loss is not repeatable: one more pair of `off` and `lazy`, then judge |

Counting wide passes toward the rest is not the way: at several clients flashnext-r9700 would rest too and then lose its useful prefetch for up to 8,192 passes after the load falls to one client.

**Result of D (26 December):** first row of the table. `lazy` +3.8 %, `none` 0.0 %, `noxp` -0.4 %; both starts of `lazy` above the limit. Fix 2 is built, in its small version.

**Host tests of fix 2.** The stream choice: prefetch open and mover shared (compute stream, one batch a pass); prefetch not open, tensor parallel, a handoff pool, a mover with its own stream (own or borrowed queue as today, four batches). A copy on the same stream records no wait and still reports only after its event. Close leaves the stream alive. The tier tests run in both modes.

**E. Card run of fix 2**, with fix 1 in both builds. `old` = own queue, `new` = compute stream.

1. `qwen4-r9700-iq4r`, straight at 4 clients, five repeats, order off, new, new, off; then the same after one client. **Pass:** `new` at most 1.5 % above `off` at the same number of drafts, at 4 and 8 clients.
2. Long conversation: three clients decode while a fourth ends a prompt of 60,000 tokens. Once each with off, old, new. Report the longest gap between two tokens of the three clients during the copy, and their step time. **Pass:** no gap longer than one normal step plus 5 ms because of the copy.
3. Return to that conversation after its VRAM was taken: time to the first token, `new` at most 5 % above `old`; the same reply as with a full prefill; `--kv-tier-verify 1` for this part, 0 failures.
4. `flashnext-4gpu` (production) and `flashnext-r9700`, one start each of old and new at 1, 4 and 8 clients. **Pass:** `new` at most 1.5 % slower than `old`. If `flashnext-4gpu` is slower, the change does not ship there.

About 50 minutes in two leases. Only after E passes is the RAM cache for the two R9700 layouts put to the owner.

**Result of E so far (26 December): point 4 passes; points 1 to 3 are open, so fix 2 stays an experiment.** One start each, median of three rounds, old to new:

| | 1 client | 4 clients | 8 clients |
|---|---|---|---|
| `flashnext-4gpu` | 19.30 to 19.46 ms (+0.8 %) | 49.66 to 49.71 (+0.1 %) | 62.99 to 62.74 (-0.4 %) |
| `flashnext-r9700` | 40.03 to 40.09 ms (+0.1 %) | 102.5 to 94.7 | 173.6 to 173.6 (0.0 %) |

- The four-client figure of `flashnext-r9700` is no gain: the rounds overlap (old 94.1 and 102.5, new 94.7 and 91.2 after the first).
- In `flashnext-4gpu` every expert is on a card, so the prefetch was idle. The run shows that fix 2 does no harm there, not that it helps.
- Known answers on `flashnext-r9700`: fix 1 alone with the RAM cache off 14 of 14 long and 14 of 14 short; both fixes with the RAM cache on the same, with identical texts. No faults. This was the last open point for promoting fix 1 (rad0140).
- No conversation was brought back from the RAM cache and no copy was verified in these starts (`verify_checked` 0). Points 2 and 3 therefore run on `flashnext-r9700`: RAM cache off, old, new, with a 262,144-token cache and `kv-tier-verify`.
- Point 1, the 4 % that fix 2 is meant to remove, was dropped with the other `qwen4-r9700-iq4r` cases while the experts-first work changes that layout. It is needed before the RAM cache goes on in the two R9700 layouts, and before fix 2 leaves the experiment.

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

2026-12-26. Part A done, part B stopped the first version of fix 1 (5 % slower at 4 clients with the RAM cache). Next: the second version (closed passes count toward the rest), its host tests, card run B2, then merge; bigcherry-4. Until then the RAM cache stays off in qwen4-r9700-iq4r and flashnext-r9700.

2026-12-26, later. The second version of fix 1 passed (B2 and B3) and goes to a PR. Next: card run D (about 20 minutes, the test build of part A), which decides on fix 2. The RAM cache stays off in the two R9700 layouts until then.

2026-12-26, evening. Run D: the cache's own queue together with the prefetch costs the 4 %. Fix 2 is needed, in the small version (copies on the compute stream, one batch a pass). Codex reviews the design first; bigcherry-4 writes it, card-free; then card run E.

2026-12-26, how to read B2 (codex's second review). The rule written before the run was: second version with the RAM cache at most 1.5 % slower than the release runs taken together, cache on and off. **At 4 clients B2 misses that rule at the slope set beforehand** and meets it only at the slope fitted to its own release runs:

| B2, 4 clients, against all release runs | 0.32 ms a draft (set beforehand) | 0.12 ms a draft (fitted) |
|---|---:|---:|
| Second version, cache on | **+2.8 %** | +1.3 % |
| Release, cache on | +2.3 % | +2.0 % |
| Release, cache off | -2.3 % | -2.0 % |

At 8 clients it is -0.7 and -0.4 %, within the rule at both slopes.

Two questions were mixed in that rule, and they have different answers:

- **Does fix 1 cost speed?** Compared with the release in the same state, cache on: no. B2 at 4 clients differs by about +0.5 % at one slope and -0.7 % at the other; B3, with one client first, passes the original rule as well. This is the ground on which fix 1 was accepted.
- **Does switching the RAM cache on cost speed in these two layouts?** Yes, about 4 % at 4 clients when the load starts there, with the release and with fix 1 alike. Fix 1 does not repair it. Fix 2 is meant to, and run E decides, against the cache off.

A promotion text for fix 1 names the miss, and gives B3 and the comparison at equal state as its evidence. It does not say that B2 passed the original rule.

Ranges to cite for fix 1 at equal state, recomputed by codex from the B2 and B3 logs over both slopes and both orders of load, second version against the release, RAM cache on in both: 4 clients -0.67 to +0.50 %, 8 clients -1.30 to -0.03 %. They replace the ranges given with the results of B2 and B3 above.

2026-12-26, closing. Owner, 26 December 2026: the work is about adding features, not about layouts. Fix 1 (rad0140) is promoted in #3839. Fix 2 (rad0143, #3806) has the return and pause starts running on flashnext-r9700, then one short run, the only one that shows what it is for: qwen4-r9700-iq4r at 4 clients, RAM cache off, on, on, off. It passes and is merged, or it is dropped; either way this item closes. Whether a layout switches the RAM cache on is not decided here.

2026-12-26, last runs of fix 2. Return and pause on `flashnext-r9700`, one start each: 15,984 blocks verified, none wrong; the reply after the return equal to cache off; first token 2.14 s against 2.06 s with the old form (+3.8 %, limit 5) and 152 s without the cache; longest gap while the copy runs 337 ms with the cache on and off. In the 2.2 s around the end of the long request the longest gap is 714 ms, 703 with the old form and 655 without the cache; one sample each, so not from fix 2.

Run F, `qwen4-r9700-iq4r` straight at 4 clients, off, on, on, off, five repeats: at the same number of drafts, on against off is +0.7 % at 0.32 ms a draft (set beforehand), -0.6 % at 0.24 (fitted), -2.6 % at 0.12; limit 1.5 %. One of the two starts alone reads +1.6 % at 0.32. Raw: 16.03 ms at 17.8 drafts against 16.81 at 20.6; tok/s 1.8 % lower with the fewer drafts. No faults. **Fix 2 passes and is promoted in #3806;** this item closes with that merge.

2026-12-27, closed. Fix 1 (rad0140, #3839) and fix 2 (rad0143, #3860) are promoted; both are in release 2130.3.0. Of the steps, 1 to 5 are done. Step 6 is dropped: the owner decides on layouts, and none changes here. Kept with it: the four-client run on `qwen4-r9700-iq4r` passes at equal drafts, one of its two starts alone reads 1.6 % against the limit of 1.5 %.

2026-12-27: the four-way switch of step 1 is kept as [a diff](../../../evidence/2026-12-27-unmerged-branches/rsc61-queue-switch.diff). Never released.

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
- 2026-12-25T13:28:53.259285+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T13:28:54.647522+00:00 (updated-by): Updated: section:validation
- 2026-12-25T13:28:54.763175+00:00 (updated-by): Updated: section:notes
- 2026-12-25T14:35:13.956228+00:00 (updated-by): Updated: section:validation
- 2026-12-25T14:35:14.042830+00:00 (updated-by): Updated: section:notes
- 2026-12-25T14:55:15.717732+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T14:55:15.806987+00:00 (updated-by): Updated: section:validation
- 2026-12-25T14:55:15.891032+00:00 (updated-by): Updated: section:notes
- 2026-12-25T17:25:02.100281+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T17:59:25.981327+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-25T18:03:32.466788+00:00 (updated-by): Updated: section:notes
- 2026-12-25T18:03:56.610157+00:00 (updated-by): Updated: section:notes
- 2026-12-26T15:09:21.483688+00:00 (updated-by): Updated: section:notes
- 2026-12-26T15:09:28.192892+00:00 (state-transition): State: in_progress → completed
