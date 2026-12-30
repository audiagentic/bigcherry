---
id: RSC44
order: 10
plan: run-serving-configuration
state: pending
created-at: '2026-12-22T10:05:39.775310+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P0
---

# Conversation KV cache on every model: one ranked method, minimum of window plus the largest request

## Description

Overlap sizing is active again after the carousel comparison on 28 December.

Since 28 December 2026 this item also holds, at the end of the notes: three recall prompts of the soak, and a cache larger than card memory.

Owner, 2026-12-22: the KV cache must work on every model. RAM holds only what VRAM has evicted, plus a rolling window copied ahead so VRAM evicts at once. Recent conversations must stay usable, also with a small RAM tier. Features, ranking and proofs: docs/design/radiance-kv-cache.md. Method lead: codex-rum64-212. Engine and rollout: bigcherry-3. NemoChonk: codex-nck13.

## Steps

0. Done 2026-12-22: owner accepted D1 to D3 of the design.
1. Replay that can prove F2 to F7 and F5b: conversation sizes in tokens per model, real snapshot spacing, parallel requests, copies that take time; record the shape of real traffic (lengths, arrivals, shared prefix lengths; no content). Diagnose why the first ranking attempt lost blocks. (codex-rum64-212, bigcherry-3; card-free)
2. Conversation rows: returned state, its lapse, rewritten and branching chains. Card-free tests. (bigcherry-3)
3. Victim order in the mechanism and the admission rule, behind the method interface; copy-all and overlap traces unchanged; decision time at 226,000 entries. (codex-rum64-212 rule, bigcherry-3 plumbing; card-free)
4. Snapshots ranked and sized for the conversations held. (bigcherry-3; card-free)
5. RAM size: minimum in bc-serve auto, start line with window, minimum and history; sizes for every model. (bigcherry-3; card-free, then one start per model)
6. Stop, save and swap: moved to RSC38 (bigcherry-4, lead's decision 2026-12-23), starting from the draft on node/rsc38-save-vram. Using the ranking there is later work, after the method is registered.
7. Qualify all five production layouts before selecting overlap by default. Keep copy-all selectable. Add a standing RAM restore check to Gate E once all five pass. **Done 30 December, #4094**; what is left of this item is in "What is still to prove".
8. Save the newest conversations that fit in one write at stop. Implemented and checked on a full Flash-Next switch. See the coverage limits in Notes.

## Detailed Solution & Technical Design

See docs/design/radiance-kv-cache.md. One method (overlap) on every model, a victim order by conversation (one-off before returned, then least recently used, ends before starts) applied at every place an entry can be lost, snapshots kept with the conversations they resume, and a RAM minimum of the window plus the largest request. No new setting and no model name in the engine.

Linear-state checkpoints and the pages they resume (2026-12-24, reviewed by bigcherry-3).

Measured (NemoChonk tp3-xtx, RAM tier on): a 34816-token prefix returns in 1.0 s at once, and cold (14.3 s) after 40 other 36K prompts although its pages reached host RAM. The checkpoint store, a fixed 48 slots, had evicted its snapshots; with 384 slots it returns in 1.0 s with the same text. The store evicts by age alone, so idle conversations lose their last snapshot first. A larger fixed count is not the answer.

Step 1 rule (rad0135, an experiment, never promoted, removed 2026-12-24; last on main at 48a04ad29): a full store evicts the snapshot that costs the fewest tokens per idle time (gap to the next live snapshot below it on its chain, over the time since its last use). Idle conversations keep their deepest snapshot, when losing it would cost more than half of it, only in slots the running sessions do not need. Each snapshot lists the snapshot keys below it, because conversations with one system prompt share the early ones. mem_test at 40 slots, scratch build: 2.5 % plain and 2.7 % with a rewriting client (limit 3 %, today 2.1 and 2.6 %). The card pass condition at 48 slots: the returning prefix reports at least 32768 cached and gives the same text.

### Step 2: size the checkpoint store with the cache it serves (2026-12-24, bigcherry-3 with bigcherry-2)

Decision: size only. The shipped eviction order stays, and rad0135 is not promoted. With 48 slots a served run returned 0 of 12 displaced conversations with rad0135 off and on, and rad0135 made live returns shallower. In the replay, a store of half the cached pages' bytes makes the shipped order as good as a store without a limit, so a new order has nothing left to gain. Evidence: docs/evidence/2026-12-24-rsc44-store-size.

Rule, in bytes, one for every model with linear state:

- V is the paged KV held in VRAM, counted in host bytes. T is the RAM tier. s is one snapshot over all ranks. R is the room left for the tier and the extra slots after every other consumer, the reserve and the slots running sessions need.
- Slots = what running sessions need today + (V + T) / 2 / s.
- When both do not fit in R, the tier and the extra slots take equal shares. What the slots do not use goes back to the tier.
- With the tier off, T is 0 and VRAM conversations still get their slots. With retention "discard" nothing changes.
- The pinned room is the live one, read once per manifest write and used for the tier, the store and the start check. The store gives
  way to it: the extra slots first, then the running want down to its floor; the tier keeps its chosen size; the floor not fitting refuses
  as today. Slots above the floor leave the calibrated drift margin free under the pin cap, because the engine re-reads the room before exec.
- With no linear state there are no slots and the tier takes what it took before.

NemoChonk: V 10,405 MiB, T 15,608 MiB, s 30.19 MiB. That is 48 + 430 = 478 slots and 14.1 GiB pinned, against 1.4 GiB today. The room is about 83 GiB.

This replaces "one host budget split once, the split chosen by replay": the replay chose half. It keeps D1 and D2, the kept chain still ends at a live snapshot, and no chunked arena is needed.

Selection: a new value "resumable" of the existing calibration key checkpoint_share, set for the NemoChonk layout first. No new setting. After the card run it becomes the default for every layout with linear state, one start per model.

Three faults to fix with it:

1. `require_measured_host_room` (v2/s8_rules.cpp) counts the store in the total but not in the pinned bytes it compares with the pin cap. 1.4 GiB went unnoticed, 14 GiB must not.
2. `NativeMeasurement` (built only by its test) filled the slot count from the plan's want; it now requires the count. The production start check
   already takes it from the manifest, which is the ledger's number (`s10_inputs.cpp`), and admission compares the plan's want with the plan's want.
3. Saving on stop: 12.4 GiB took 32.6 s. A full save here could reach 39 GiB and about 105 s, past the 60 s stop grace. No shipped NemoChonk layout saves. A layout that sets prefix-cache-save together with "resumable" is refused at start. RSC38 may lift this.

The card run passed and rad0135 is removed. To return to it, take the patch from main at 48a04ad29.

`--checkpoint-slots` with a count of its own works only outside bc-serve today: a managed start refuses any count but its own.

### Overlap size, 28 December 2026

This work resumes the overlap comparison. Leave shipped layouts and the default method unchanged. Put `overlap-size` beside `kv-cache-method` in the model settings. Reject an explicit size with any other method. Validate the whole value during inspection and normal startup. Keep the policy, arithmetic and counters in components/kv-cache, with rad0082 supplying configuration and call sites. No new scheduler policy.

```text
R = max over participating groups of ceil((pool blocks / 4) / blocks per entry)
C = usable host slots after sizing
V = paged VRAM token capacity / tokens per entry
auto (omitted) -> R, with immediate demand handled by the existing bounded flush
reserve -> R
responsive -> 2 * R
all -> select copy-all before configuring the tier
N x reserve -> N * R
N% kv -> ceil(N * V / 100)
N MiB -> ceil(N * 1048576 / host bytes per entry)
target = min(C, max(R, requested))
```

Use checked integer arithmetic, case-insensitive units and optional spaces. Reject invalid expressions before allocation. Resolve against actual tier geometry, including zero capacity. Use one target for the prefix front, surplus copies and writeback victims. Preserve immediate reclaim demand and restore protections. Free host slots can still receive copies. Warn when overlap leaves no permanent room. A full overlap window lost 37% reuse versus copy-all in the review simulation. Use actual copy-all for all. Positive decimals are accepted and bare integers mean MiB.

Report target entries and bytes at start and in /sessions beside cumulative reclaim wait count and time. Count a blocked room-making call once even with repeated flush batches. Exclude background writes. Test parsing, boundaries, zero tier, mixed groups, propagation, stats and the same carousel schedule for all choices plus copy-all. Record reused tokens and waits, then one short card check. Update SETTINGS, cache design and feature index. Run the offline suite.

## Code Samples & Guidance

### Step 2 sizing (serving ledger)

```
# ledger.h: CheckpointStore gains cache_vram_bytes = ceil(pool_tokens / block_tokens) * tier.slot_bytes

idle_store(R, V, T):            return min(R - T, (V + T) / 2)          # bytes, T <= R

split(R, V, target, minimum):                                          # sizes tier and store together
    if target + (V + target) / 2 <= R:   return target, idle_store(R, V, target)
    T    = min(target, max(R / 2, min(minimum, R)))
    idle = idle_store(R, V, T)
    T    = min(target, R - idle)                                       # what the slots leave goes back
    return T, idle

host_ledger, share == "resumable":
    R = room_with(want_slots).bytes                                    # refuses as today if the floor does not fit
    if the running want itself does not fit: behave as "want" (shrink towards the floor), idle = 0
    if not retention_keep: idle = 0
    slots = want_slots + idle / slot_bytes                             # rounded down
    explain: "want 48 + 430 for 26013 MiB of cached pages"
```

`measured_host_kv` forces share "want" today and gives the tier all the room. With "resumable" it calls split() with the owner's expression as target and the tier minimum of step 5 (today: one block). `resources_of` then receives the chosen tier and only calls idle_store(), so both places give one answer. A fixed host-kv-mib skips split(). `pool_room` keeps sizing the expert pool with the floor.

### Engine wiring of the conversation order, as built (experiment `kv-conversation`, rad0133)

Host-tier victims only. The ranking method is not registered, so no config selects this path; every registered method takes the path it did (their recorded traces are unchanged).

It differs from the first design: the exclusive methods already give up host entries one leaf at a time and count admissions, so the order chooses the conversation and the existing leaf rule supplies pins, shared stems and gapless prefixes. No eligibility events are kept.

```
entry leaves VRAM, or takes a place:   admissions += 1
note_session:    absorbed rows leave the order; returned = old.returned or the new chain extends an old row
                 past what the other rows share with it; rank(row, now, admissions)
drop_session:    erase from the order

host victim, for a ranking method:
    if the oldest host leaf is on no row: take it
    repeat: row = order.victim(admissions, host capacity)
            cut off the row's blocks that are gone (empty row: drop it)
            if the row is the arriving entry's own, or its deepest block is not an idle host-only leaf:
                pass it over for this decision
            else take that block
    nothing removable: drop the arriving entry, keep what is held
```

Disproving test (`bc_kv_cache_contract_test`, only when rad0133 is composed): two conversations that have each returned leave VRAM for a 12-entry host with a 2-entry window. The ranked method keeps all 8 entries of the latest return; the control, `overlap`, keeps 3. A short one-off then takes the older return's entries. A long one-off, past one host turnover, takes from the end of the latest return and leaves a prefix.

Correction to the design: it required the latest return to survive two one-offs of 8 entries each. The ranking rule lapses that protection after one turnover of admissions, so this was wrong.

Open for the ranking rule's author:
- Admissions are sampled at last use, so a conversation's own entries leaving VRAM count towards its lapse.
- A lookup hit that never republishes is not a return.
- Rows restored from a save are not ranked; their entries go first, oldest first.

Not measured yet (stop rule): decision time at 226,000 entries against overlap, and the token replay.

## Files



## Validation

Card-free: the replay proves F2 to F7, F5b included, of the design's table; engine contract and trace tests pass; the other methods' traces are unchanged; decision time at 226,000 entries is measured. Card, one short lease per model: F1, F3, F7, F8, F9, and F10 where a save is configured. Gate E gains a return to a conversation with cached tokens above zero.

Step 2, card-free: ledger cases for room ample (478 slots from the NemoChonk figures), room short (equal shares, remainder returned), tier off, retention discard, no linear state (unchanged), and every other share value unchanged. The manifest, the S8 check and the engine's argument carry the same count. The pinned check refuses a store that does not fit the pin cap. A sum of tier and store never exceeds the room.

Step 2, card: NemoChonk, shipped order, one build, 48 slots against "resumable", in both orders of the arms.
- Conversations return after 4, 8, 16, 24 and 32 others, and the 12 + 30 run is repeated. Every return whose pages are held is warm, and no return is shallower than at 48 slots. Collect /metrics, so that lost pages and lost snapshots can be told apart.
- Some returns rewrite the end of the last message.
- Decode at 1/4/8 clients and cold 32K prefill stay within the spread of the 48-slot arm.
- Start time, pinned bytes and free RAM are recorded. Repeated prompts give the text of the 48-slot arm where that arm is itself repeatable (temperature 0 varied between runs on 2026-12-24).

## Effort & Risk

Large. Risks: the first ranking attempt failed for an undiagnosed reason; snapshot models may need more snapshot memory than the host has; the minimum is large for long presets (about 38 GiB for 27B at 819,200 tokens); no recorded traffic exists to judge the ranking. Step 2 (from review): under the shares other than "resumable" a host whose smallest room is the pin cap is filled to within one slot and the start check now counts the store, so a few MiB lost between the manifest write and exec (likeliest with helpers) would refuse a start main let through; not seen. If it shows up, those shares take a margin too, when the tier is sized.

## Standards



### What is still to prove, 30 December 2026

| Check | Proven | Left |
|---|---|---|
| F1 | no reclaim waited in the five capped runs | share of blocks that leave uncopied under steady load, below 1 % |
| F2 | cache contract and traces | the bound over a full replay of real traffic |
| F3 | partial returns on every model | a conversation of full length, forced out of card memory completely |
| F4, F5, F5b | the newest three survive a model swap | last to leave, use beside single questions, new paused conversations against quiet ones |
| F6, F7 | restored prefixes and snapshots on live hybrid models | every kept chain has its parent and its snapshot, at real spacing |
| F8 | right answers on all five; full verification on the 27B | full verification on the other models |
| F9 | no loss of speed when the default changed | nothing |
| F10 | swap on Flash-Next and the 27B; Gate E restores on each release | nothing |

F2, F4 to F7 and the part of F1 without cards need long, realistic traffic in the replay of [RSC67](RSC67.md). The owner decided on 30 December that real traffic is recorded only when it is needed, not now. So first replay the 27B trace that exists and a made-up one with the lengths of known sessions; ask for real traffic only if those two leave a question open that changes a setting. F3 and F8 need one start for each model; they go along with starts that take place anyway.

### Result of the replays with made-up traffic, 30 December 2026

[Numbers and method](../../../evidence/2026-12-30-rsc44-snapshots/README.md). Real traffic is not needed for these questions:

| Question | Answer |
|---|---|
| Overlap or copy-all? | Overlap. Level in mixed use, 7 % fewer tokens computed with many long conversations, 2 % more in a coding session |
| Is 1.5 times the card cache enough RAM? | Yes. Twice as much saves 8 % in one of three cases and nothing in the others |
| Are 72 snapshots enough on the 27B? | No. 144 save 23 and 33 % of the computed tokens for 12.2 GiB more RAM |
| On Flash-Next? | Only with 8 GiB more RAM, which its layout does not have today. Leave it |

**Recommendation for the 27B: 144 snapshots, RAM cache unchanged.** The owner decides, since it changes a production layout. The existing share `resumable` would plan about 390 snapshots and 67 GiB for them; 288 already show nearly all of the gain, so that is too much RAM for what it adds.

Steps:

1. [ ] Owner: 12.2 GiB more RAM for the 27B, yes or no.
2. [ ] A limit for the idle part of `resumable`: at most as many again as running sessions want. One calibration value for each layout, no model name in the engine. NemoChonk keeps its number. Card-free test for both.
3. [ ] In the next 27B start that takes place anyway: 144 snapshots planned and held, start time, free RAM, and a conversation that returns after 100 others.
4. [ ] Qwen4 and Glimmer: replay with their own sizes, two arms each, before any change there.

Still open from the table above: the replay does not print how many blocks leave the cards uncopied (F1) or how many are held twice (F2). Both are counted already; print them the next time the tool is built. F4, F5 and F5b need three short made-up cases of their own.

## Acceptance Criteria

All five production models use overlap by default after qualification. Keep copy-all selectable. Each RAM tier meets the design minimum or reports its shortfall on startup. F1 to F10 pass. No repeatable decode or prefill regression is allowed. Preserve or improve reuse, confirm actual RAM restores, zero blocking reclaims, correct answers and a snapshot-backed return after a model swap on each model.

Gate E exercises each production layout with a short conversation, enough intervening traffic to evict it from a capped card pool, and an identical return. Require an increase in restored tokens from fresh counters as well as reused prompt tokens and the right answer. A warm VRAM hit alone fails the check. Keep the traffic to seconds per layout and keep qualification timing independent of the cap.

## Notes

Already done, local and unmerged: host-kv-mib auto for the Qwen4 layouts, flashnext-r9700 and qwen27b-tp3-long-q8-bf16 (node/cache-ram-tier); replay harness (node/cache-replay); save of VRAM-only entries under an exclusive method, not ready (node/rsc38-save-vram). Related: RSC30 (methods and seam), RSC31 (RAM cache follow-ons), RSC38 (swap).

Already done, local and unmerged: host-kv-mib auto for the Qwen4 layouts, flashnext-r9700 and qwen27b-tp3-long-q8-bf16 (node/cache-ram-tier); replay harness (node/cache-replay); save of VRAM-only entries under an exclusive method, not ready (node/rsc38-save-vram). Related: RSC30 (methods and seam), RSC31 (RAM cache follow-ons), RSC38 (swap).

Review of the engine wiring (rad0133, 2026-12-23): merge as an unregistered experiment. The lapse after one host turnover is intended (not counting a conversation's own admissions could pin a full tier for good), so large returns are not guaranteed and the replay against overlap must pass before the method is registered.

To fix before registration:
1. A lookup hit on a conversation's private prefix (not the shared stem) refreshes its rank even without a publish.
2. Rows restored from a save may start cold but regain rank on real reuse.
3. drop_session clears `rowed` on blocks another row still owns (rad0133, kv-ranked-kvtier-cpp-6); such a block can then go ahead of its owner's rank.
4. A retained cut must end at a resumable checkpoint.

Already done, local and unmerged: host-kv-mib auto for the Qwen4 layouts, flashnext-r9700 and qwen27b-tp3-long-q8-bf16 (node/cache-ram-tier); replay harness (node/cache-replay). Related: RSC30 (methods and seam), RSC31 (RAM cache follow-ons), RSC38 (swap).

Review of the engine wiring (rad0133, 2026-12-23): merge as an unregistered experiment. The lapse after one host turnover is intended (not counting a conversation's own admissions could pin a full tier for good), so large returns are not guaranteed and the replay against overlap must pass before the method is registered.

To fix before registration:
1. A lookup hit on a conversation's private prefix (not the shared stem) refreshes its rank even without a publish.
2. Rows restored from a save may start cold but regain rank on real reuse.
3. Fixed: a block shared by two rows lost its mark when one was dropped; rad0133 now counts the rows that walk a block.
4. A retained cut must end at a resumable checkpoint.

Decision time (card-free cost benchmark, 2026-12-23): FAILS the stop rule, so the method stays unregistered. At a 226,000-entry host, turn tick median over two runs each: overlap 240 and 244 us, ranked 365 and 371 us. At a 459,000-entry host with 8,192-entry chains, publish plus room median: overlap 108 and 110 us, ranked 140 and 143 us; that run drops no host entry. The owner count did not change the second figure; its cause is not yet found.



Review of 2026-12-23 (card-free, on the tier code):
1. Fixed for overlap and in rad0133: with the host full, PrefixCache::admit removed a refused entry with everything that followed it. Conversations leave VRAM end first, so what was kept was a remainder (11 entries into room for 10: none). An entry others follow now stays and an end goes.
2. The same defect made the ranked method destroy the returned conversation it protects when conversations share a system prompt. Fixed with 1; needs a test in the gate once the method can be composed there.
3. Open: a turn that rewrites the last stored block starts a new one-off row, so the conversation never counts as returned. Section 4 of the design says it does. Fix 1 of the first review must pass on the returned state, not only the rank.
4. Open: blocks loaded from a save, or recomputed after an eviction, are on no row once their conversation goes on, because only the new tail is counted.
5. Open: the ranked turn costs about 370 us against 240 us; cause not found (not the publish walk, not the chain copy).
6. Open: the admission count is kept twice (PrefixCache::admitted_ and IdleTiers::admissions_).

Correction: no gate ran the kv-cache component's tests before this change. #3482 and the text above said the component tests covered its disproving test and the recorded traces; they did not. The contract and order tests now run in the host step of radiance-build. bc_kv_cache_trace_test does not: 6 of its 10 copy-all scenarios differ from the traces recorded on 2026-12-01. Upstream's second trim pass (since 2.8.0) moves where three of them start to differ but does not explain them; find the rest before recording again. The overlap fix leaves all ten copy-all traces byte-identical.

bc_kv_cache_trace_test explained and recorded again (node/kv-trace-rerecord). Composed sources still on disk: 2.4.1 and 2.7.0 match the December traces, 2.8.0 differs in the six scenarios. With three upstream 2.8.0 behaviours switched off (the second eviction pass for refused entries; the new write-back stall rules; room kept across plans behind pinned entries) the source of 2026-12-23 matches all ten, and dropping any one of the three leaves failures. All three are absent from upstream v2.7.0 and present in v2.8.0, so none is ours. The test is now in KV_CACHE_TESTS.

2026-12-24, bigcherry-3: step 2 design written (sections Detailed Solution, Code Samples, Validation). It uses the byte sizing and the equal shares of bigcherry-2's draft (#3622), at half the size. Implementation: bigcherry-2. Review and card pass decision: bigcherry-3.

2026-12-25. One remaining step, all others wait for it: compare `overlap` with copy-all on flashnext-4gpu (RSC59 trial 10), bigcherry-4, parked by the lead. Pass: `overlap` becomes the one method and copy-all goes. Fail: copy-all stays and this item closes.

2026-12-27: the replay harness and its tables, with an unfinished keep-recent method, are in [cache replay](../../../evidence/2026-12-22-cache-replay/README.md).

### Flash-Next prompt writeback, 28 December 2026

One private start per method, same four-card layout, 28 distinct prompts then eight exact returns. Both got 36/36 correct. Neither restored from RAM. The three recent hits came from the card. This comparison cannot decide RAM restore performance.

| Method | Reused of 1,371,951 tokens | Fresh or reread | Reclaim calls | Waiting requests | Total wait | Mean first token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| copy-all | 111,616 | 1,260,335 | 1 | 1 | 1.418 s | 9.703 s |
| overlap | 111,616 | 1,260,335 | 168 | 6 | 47.385 s | 9.760 s |

The six requests that waited with overlap spent a median 8.286 s in flushes, p95 and maximum 8.866 s. The sum is 13.49% of aggregate first-token time versus 0.41% for copy-all. This is scheduler time blocked on an event behind outstanding device work. It cannot be added to first-token time. No spread estimate from one pair.

**Cause.** Copies start early. Before pressure, 14–15 background batches of 294 entries land per prompt. Each 2,048-token step can consume 512 four-token entries. On the shared compute stream rad0143 caps writeback at one 16 MiB staging batch and a tick can miss an issue while a previous copy is pending. Once the clean front runs out, room making synchronizes the queued copy, then covers the shortfall. Request 26 issued 3,052 flush entries, exactly 14 × (512 − 294). Across requests 24–29, 54,996 entries landed in 208 batches with zero host drops. A full host and one-victim batches cannot explain this case. Copy-all flushed 74,088 entries in 1.418 s. Even charging that rate for all 54,996 entries gives about 1.05 s. This is a scale estimate, not a device timer.

**Trial.** In the existing tier tick under the scheduler lock, use only admitted prefill remaining after prefix reuse. Widen overlap and copy-all on the step stream during a known prefill without concurrent decoders. Express outstanding tokens as entries, cap at two step budgets to cover the issue tick and one missed poll, and never exceed the existing four-batch staging limit. Leave the host retention window, flush demand, transfer queue, restore protection, idle, mixed and decode paths unchanged. No extra waits, allocations or settings.

```
limit = max_beside
if prefill_only and max_beside < max_copy:
    remaining = sum of admitted uncomputed prompt tokens, saturating at INT64_MAX
    target = round_up(ceil(2 * max_tok / entry_tokens), max_beside)
    limit = max(limit, min(max_copy, target, ceil(remaining / entry_tokens)))
plan_writeback(limit) on the normal asynchronous path
```

Test short tails, mixed steps, skipped polls, clipping and unchanged decode in the host fixture. Replay the Flash-Next geometry in the carousel, reporting reuse, waits and batch sizes. Compare original and trial overlap in one card pair on the same 36 requests, tracking issued flush entries and waits as well as first-token time. Reject lost reuse, wrong answers or a repeatable slowdown. Treat a full-tier victim change separately if a trace demonstrates it.

**Paired first tokens, overlap minus copy-all.** One start each, identical request order.

| Requests | Overlap reclaim time per request | First token difference |
| --- | ---: | ---: |
| 24–29 | 5.76–8.87 s | +255 to +426 ms, mean +367 ms |
| Other 30 | 0 | median +28 ms |
| 23 alone, where copy-all waited | 0 | −736 ms |

The trial must bring 24–29 back to the other requests’ spread. Count eligible ticks and total prompt ticks. Take the existing next_step_held result and exclude any running decoder. Mixed steps keep one batch. With a copy every other tick, 1,024 entries only replace two steps of 512. Test rounding that budget up to whole staging batches (1,176 here), capped by admitted work remaining and staging capacity, and verify the clean front grows. First repeat the two schedules with private resumable calibration. At request 28 only the newest 13 conversations retained snapshots out of 28. A method comparison needs actual restores.

### Removing reclaim waits in order

Target zero blocking reclaims at unchanged or higher reuse. Keep the blocking fallback for correctness. Count every successful reclaim as today and also check flush attempts, evictions, host drops, copy failures, correct answers and first-token latency. Moving the same delay into admission fails. Compare the same request sequence with fresh counters after each request, including returns that require a restore. Measure requests 24–29 separately on the original Flash-Next run. For each change compare fill, short and long returns and decode. Reject repeatable losses. Measure after each step and skip the next only on paths with no remaining waits.

1. **Prefill budget.** Test the bounded asynchronous copies above with both scheduler fixtures and a carousel that skips every other poll. Measure the remaining waits on the cards. The budget changes neither mixed steps nor decodes.
2. **At admission.** After restoring the protected chain and finding its actual reusable prefix, estimate the new pages for the admitted uncached suffix using the planner's page count. Subtract free, reclaimable clean and already scheduled pages once. Only if waits remain and the forecast exceeds the window, combine this with step 4. Under the scheduler lock keep the larger goal separately from set_demand, which replaces the ordinary goal and is cleared by flush. Issue the first available batch on the step thread before queuing compute, reusing the existing pump and its ownership checks. No waiting or copying in a request handler. Refresh demand from live requests and clear it on cancel, completion or a shorter suffix. Never evict a return's own pages.
3. **Separate queue, only after design review.** If a copy still waits behind compute, test a dedicated prefill transfer queue only where all ranks can provide one. RSC61 found contention with expert prefetch during decode. Keep that path unchanged. Per rank wait on the last writer of the source, record completion after the copy, and release pages only after every rank completes. Exclude exports, restores and active staging slots. Bound queue depth by current staging. If ordering requires waiting behind all prompt work or there is no independent queue, retain the current path. Test cancellation, stop, reuse and decode under pressure before considering this change.
4. **Spare RAM.** If the upcoming clean front still runs out, temporarily extend it into otherwise free host slots. Preserve permanent history, protect restores and do not displace host-only entries to speculate. Stop at the first of forecast demand, available host slots and staging capacity. Fall back to the ordinary retention rule when pressure returns. Check capacity at the distance separating overlap from copy-all.
5. **Copy-all.** In the first run request 22 ended with 513,348 of 524,288 tokens occupied. Request 23 triggered one 1,418 ms reclaim with 74,088 entries newly issued by flush. Unlike overlap, the ordinary copy-all planner does not clip to the shortfall. The 64-round loop can land an in-flight batch and 63 more of 1,176 each. Test the prefill and admission budgets with copy-all so copies finish before eviction. If a shortfall remains, stop each ordinary pressure flush once enough clean pages exist and resume the backlog asynchronously. Leave save, restore and shutdown drains intact. A shorter wait still fails the zero-wait target.

```
on_admit: forecast = pages_for(uncached_suffix)
before_issue:
    missing = max(0, forecast - free - clean_reclaimable - pending_usable)
    if forecast > window and safe_to_issue and missing > 0: schedule(min(missing, staging_room))
    if approved_queue and prefill_only: order_after_producers_per_rank()
    if spare_slots: extend_clean_front_without_new_victims()
on_completion: settle_finished_copies_then_recompute_forecast()
on_pressure: trim_clean_first_then_flush_only_if_required()
```

Flash-Next snapshot control, same 36 requests. With 158 slots instead of 72 both methods reused 302,976 of 304,623 return tokens instead of 111,616. Copy-all and overlap averaged 194 and 260 ms to first token on returns. Overlap restored 191,340 tokens from RAM and recorded 150 reclaims totalling 41.73 s. The copy-all return counters were cached for the full eight returns, so only its fill wait of 1.41 s is established. Use `/sessions?fresh=1` for all subsequent measurements.

### Keeping resumable snapshots over a model swap before step 8

For a managed kept file with resumable checkpoints, retain the existing RAM, folder, pinned memory and shared-memory admission checks. Include every snapshot slot in the byte estimate. If RAM is short, spill to disk only if configured and safe, otherwise explain the refusal with sizes. Keep the unmanaged explicit prefix-cache-save refusal until its shutdown timeout has been checked.

```
if clean_stop and kept_file and (disk or resumable):
    save_before_stop() and add its measured duration to shutdown grace
    if no write begins within grace: fall back to bounded stop
on_start: load the matching file before admitting requests
```

Test a slow write, a save that never begins, insufficient room with and without overflow and loading the file again. Check one real swap and report save time separately from request latency. For the five production layouts use private copies, freeze the request sequence per layout, compare three untouched returns per distance including the gap between the methods' capacities and after host eviction. Record actual card and host capacity, overlap, snapshot slots, pinned room, fill and return waits separately, reuse, first-token time, five decode samples and final eight-client performance.

### Five-layout qualification before changing the default

Use overlap on every candidate, with resumable snapshots where needed. Keep copy-all selectable. The default changes only after all five pass. In private comparison copies cap context and the shared card pool at 524,288 tokens with host KV requested at 1.5 times that pool. Flash-Next retains its existing 12 GiB host tier. Record effective capacity, snapshot floor and slot count, with each result. The baseline uses the current method. Never change a production layout to run a comparison.

Require host restores on real returns beyond VRAM, at least the baseline reuse, correct answers, zero blocking reclaims on fills and returns, no repeatable loss on decode, and a snapshot-backed return after switching models. Verify startup memory and compare five one-client decodes and an eight-client burst. A miss beyond total capacity is a control. An unmet check remains open.

| Model | Baseline | Fixed overlap | RAM restore and swap | Decision |
| --- | --- | --- | --- | --- |
| Flash-Next | E1, 72 slots, 139 fill and 30 return waits | H1, 158 slots, 36 correct, zero waits, 302,976 reused | 229,224 restored live. Newest conversation missed after switch | Step 8 required |
| 27B | Q27A overlap, 80 slots, 0 long hits | Q27C 260 slots, 3 long and 3 inside hits, zero waits | Full size passed, 3 × 38,336 restored, zero waits. Reduced switch passed via disk, production exceeds folder | Live tier passed |
| Qwen4 | Q4A copy-all, 88 slots, 0 long hits | Q4B, 186 slots, 58 correct, zero waits | 3 long, 3 inside and 3 between hits. Reduced switch passed in RAM | Reduced passed |
| NemoChonk | Copy-all with resumable | 263 slots in both arms, zero waits, 61 correct | 98,256 tokens restored between tiers. Reduced switch passed in RAM | Reduced passed |
| Glimmer | Copy-all | 174 slots, zero waits, 62 correct | 9/9 inside capacity. Reduced switch passed in RAM | Reduced passed |

E1 used build 8be2365a, F2 used 21730c5b. Prefill issued 104,377 and 199,916 entries respectively. Flush issued 17,004 and zero. The 49.786 seconds recorded inside reclaims in E1 include time that the cards spent working. F2 shared the host with builds and establishes counter changes only. Steps 2–4 are unnecessary on this 36-request path.

### Recent conversations under pressure

Reduced 524,288-token cap. Q27A and Q27B used 524,304 device tokens,
786,464 host tokens and a 131,072-token overlap. Even the baseline had
80 slots against 72 over a larger production pool. Both answered 58/58
correctly with zero fill and return waits. The three long returns went
from zero to 115,008 restored tokens and 16,163 to 250 ms mean first token.
Fill averaged 16,160 and 16,339 ms. Decode at one and eight clients was
373/882 and 373/880 tokens/s. Older files 12–14 survived but files 22–24
were missing after RAM filled. Q4A at the same cap had 524,400 device
and 786,612 host tokens, no RAM restores, no waits, 5,995 ms fill,
6,019 ms long return and 384/1,347 tokens/s.

Q4B and H1 used 4e34d9ed5 (build 2a08d857). At the same 524,288 cap
Q4B averaged 5,916 ms per fill and 68 ms per long return, with 383/1,354
tokens/s. Long, inside and between restored 114,948, 113,988 and 113,604
tokens. Between was 0.99M tokens back, within 1.18M capacity. On 27B it
was 1.18–1.34M back. All three outside controls missed on Q4B.

Flash-Next H1 averaged 10,568 ms per fill and 203 ms per return against
10,560 and 6,706 ms for shipped A1. Decode reached 205 and 485 tokens/s
at one and eight clients. F2 with 72 slots had zero waits and reused
111,616 tokens, as many as E1.

Rank removable ends by whether a request returned in the last host capacity
of departures, then last use, then reverse depth. Count refused departures
so a full tier of returns ages. A parent with children keeps its place.
Check the index against a scan after random operations. The 40-file
host replay must restore files 22–24 and may lose files 12–14.

Host carousel, fully reused returns over the final two cycles of four,
64 entries per conversation and 32 conversations of usable capacity.

| Loop | Older first | Recent first | Copy-all |
| --- | ---: | ---: | ---: |
| 26 | 52/52 | 52/52 | 0/52 |
| 32 | 64/64 | 64/64 | 2/64 |
| 35 | 53/70 | 0/70 | 6/70 |
| 40 | 53/80 | 0/80 | 0/80 |
| 48 | 20/96 | 0/96 | 0/96 |

Recent first loses all reuse in an oversized strict rotation. With a hot
set and intervening competitors the older, recent and copy-all methods
reused 112,704, 102,400 and 105,728 tokens respectively. A lab-only split
adjusted by displaced and refused keys returning reused 106,624 but did
not recover any oversized loop. Keep the split out of the default.

### Switch coverage and order check

Q27C (28168368f, build 4a7b5769, cap 524,288) passed the order check.
All 58 answers were correct with no waits. Long returns restored 115,008
tokens at 250 ms mean first token. Files 22–24 restored 110,592 at 667 ms.
They reread 801–933 tokens because the last interval snapshot was at
36,864 and their tails were too short for an end snapshot. Files 12–14
and 0–2 missed. Decode measured 373 and 881 tokens/s at one and eight
clients. Median paired fill time rose 11 ms across 32 misses before a
concurrent host test. The first fill took 21.0 s against 16.7 s, one sample.

The final turnover fix (4e34d9ed5, build 2a08d857) passed the host suite
and 58 serving tests. With a private 4 GiB KV tier, one conversation per
model, the switches below restored the expected answer with zero waits.
Glimmer resumed at a multiple of 2,048 and reread 1,748 tokens.
27B first saved in RAM, moved to disk for the next start and loaded from
disk. Before step 8 a stop could write twice, first the host copies and then the
complete file. A disk save took 12.0 plus 10.5 seconds.

| Model | Reduced restore, tokens / ms | Shipped host KV + snapshots in GiB | Fits empty 32 GiB folder |
| --- | --- | --- | --- |
| 27B | 38,336 / 230 | 65.29 + 12.20 | No. Full-size live tier passed with 3 × 38,336 restored and zero waits. |
| Qwen4 | 38,336 / 63 | 16.99 + 6.89 | Yes |
| NemoChonk | 34,816 / 159 | 31.70 + 29.24 | No |
| Glimmer | 32,768 / 767 | 51.87 + 10.38 | No |
| Flash-Next | 0 / 10,677 after switch | 12.00 + 7.91 | Yes |

Capacity figures come from the shipped Gate E starts. The folder check
also needs free host memory. These sizes do not predict the size under
a different snapshot policy. With 370 resumable slots the full 27B trial
pinned 127.5 GiB (64.80 + 62.70), 50 GiB more than the shipped 77.5 GiB. No full-size kept file was requested.

### Step 8. Save what fits after #3999

**Problem.** Before this change a start kept the cache over a swap only when the folder had room for the cache's full capacity plus every snapshot slot. The 27B needs about 77.5 GiB with the shipped snapshot store; `/dev/shm` commonly has 32 GiB. So it keeps nothing, even when the cache is nearly empty.
A stop also wrote the file twice. It saved host copies first, then tried the full cache. The smaller first write determined the grace period for the second.

In H1 the pre-stop save wrote 29.37 GiB in 11.0 s. The final save
needed a second file before rename and failed for lack of space in the
32 GiB folder. Qwen4 started alongside the first file. Flash-Next loaded
904,328 tokens and 158 snapshots in 10.7 s on return, yet the newest
38,355-token prompt had zero cached tokens. The answer was correct.
A successful initial save or load alone cannot prove reuse.

**Rule.** Keep as much as fits, newest conversation first. Refuse only when not one resumable piece fits. Always log what was kept, what was left out and which limit applied.

**Budget, read when the save starts, not at the model's start**

    room   = free bytes in the folder
    if folder is memory-backed: room = min(room, MemAvailable - host reserve)
    budget = room - file header and tables
    if the previous file of this config is what makes it short:
        remove it first and add its size (log it; a save cut off after that leaves nothing)

The engine measures each folder at the write. It chooses the folder that keeps more tokens and prefers RAM on a tie. There is no new setting.

**Selection, a pure function, tested without a card**

    for conversation in rows, by the method's order (saved_before of its newest entry):
        cuts = its snapshot positions, longest first     (models that resume at snapshots)
             = its whole entries, longest first          (models without snapshots)
        for cut in cuts:
            cost = entries up to cut not yet chosen * entry bytes
                 + snapshots chosen for this cut not yet chosen * snapshot bytes
            if cost <= budget: take them; budget -= cost; break
    order the chosen entries parents first

- Shared beginnings are counted and written once.
- With each cut take its own snapshot; add the conversation's older snapshots only after every conversation had its turn, newest first, while room is left. They serve branches, not the plain return.
- A block without its parents, or a cut without its snapshot, is never written: it could not be used after a load.
- Entries that exist only on the cards are copied to the host in this order, and only the chosen ones. The previous copy step filled the whole host capacity.

**One write**

    on a managed stop:
        drain requests and join ranks before taking the final view
        settle outstanding copies, select complete prefixes within the budget
        copy selected device-only entries and bind their host slots
        write once, recording the final result for the session and stop client
        treat a missing final report as a failure

The stop's grace is extended by progress of the running save (completed copy batches or growth of the temporary file), not by the length of an earlier save. A save that makes no progress for the normal grace is cut off as today.

**Start.** The check for capacity plus all snapshots goes away. The RAM tier and a checked folder must be available, and a card sharing memory with the CPU still disables keeping. Before measuring and before launching helpers, compute the mailbox size from the container shape and rank counts with the worker's layout function. On the shared-memory mount check free bytes separately from host RAM. Move kept files to disk if configured or drop them until the mailbox fits. Consider the starting model's file last.

**Tests without a card**
1. Budget larger than the cache: the file has the same content as today.
2. Budget for part of it: newest conversations whole, next one cut at a snapshot, older ones absent; the file loads and every kept conversation resumes at its cut.
3. A shared beginning is paid once. A conversation whose shortest cut does not fit is passed over and a smaller older one is taken.
4. No room for any cut: no file, one log line with the figures.
5. The previous file is removed only when it is needed for room.
6. A late request that finishes during the drain is included in the single shutdown write.
7. Give the folder room for 1.5 files. Verify a single write fits. Force a final write failure and require both a session event and an explicit failure in the bc-serve stop output, even if an older file exists.
8. Resumable and window snapshots (27B, Glimmer shapes) and a model without snapshots.
9. A stalled write is cut off; a slow one that progresses is not.

**Original full-size follow-up**
27B at production size, cache filled past 32 GiB, swap to Qwen4 and back: the three newest conversations return from RAM with right answers and 0 waits; record kept tokens of held tokens, save time, GiB/s and total stop time. Check that the kept Qwen4 file survives the 27B start or the log explains its removal to make room for pinned memory. Repeat with the disk folder for the rate only.

**Acceptance:** a returning recent conversation is restored after a swap on every production layout with the default folder, each stop writes once when nothing changed, and the serving README states the new rule in place of the capacity check and the double write.

**Open point to measure, not to guess:** time. RAM wrote at about 2 GiB/s and disk at about 0.3 GiB/s, so 32 GiB is about 16 s and a 65 GiB disk file over 3 minutes. If the measured swap delay is too long on disk, limit the disk budget by time as well; the newest-first order already makes that safe.

### 27B full-size confirmation

The same 4e34d9ed5 build with the production context limit and private
resumable calibration started with 931,504 device tokens, 1,386,592
host tokens and a 232,864-token window. After 1,067,532 tokens of fill,
three returns more than a million tokens back each restored 38,336
tokens. Mean time to first token was 248 ms. All 31 answers were
correct with zero blocking reclaims. The first fill took 18.29 s and
the other 27 averaged 15.89 s. Decode reached 374 tokens/s at one client
and 861 at eight. The latter is a single sample at a different capacity
from the reduced comparison. This check did not request a kept file.

### Reduced cache comparisons after #3999

The private runs capped context at 524,288 tokens. Each pair used the
same prompts, order and cache geometry. Copy-all used build 8be2365a
and overlap used 2a08d857. The builds differ, so single-run decode
changes cannot be attributed to the cache.

| Run | Slots | Fill mean ms | Requests 44–49 median µs/token | Decode tokens/s, one / eight | Between restored tokens | Between first token ms |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| NemoChonk copy-all NCA | 263 | 9,306 | 263.69 | 196 / 722 | 0 | 9,155 |
| NemoChonk copy-all NCA2 | 263 | 9,325 | 268.13 | 196 / 720 | 0 | 9,246 |
| NemoChonk overlap NCB | 263 | 9,347 | 268.65 | 198 / 719 | 98,256 | 577 |
| NemoChonk overlap NCR | 263 | 9,336 | 267.97 | 198 / 719 | 98,256 | 571 |
| Glimmer copy-all GLA | 88 | 14,271 | — | 341 / 732 | 0 | 14,160 |
| Glimmer overlap GLB | 174 | 14,228 | — | 350 / 747 | 97,872 | 658 |

All runs had zero blocking reclaims and correct answers (61 per NemoChonk
run and 62 per Glimmer run). The faster interval in NCA did not repeat.
NemoChonk's snapshot count stayed constant. Glimmer's snapshot memory
rose from 9.5 to 18.8 GiB pinned. Its long returns went from 14,418
to 837 ms with 97,872 tokens restored. All nine Glimmer returns within
capacity hit on overlap, against three on copy-all. Outside controls missed.

### Step 8 switch check, 29 December 2026

Used code 930b42fb6, build e5dbf42e, with private layout copies and the
resumable policy. Flash-Next had its full 12 GiB host KV tier and 158
snapshot slots. Qwen4 used a reduced 4 GiB tier and a 524,288-token cap.
The switch tested correctness while builds could run alongside it.

The first attempt exposed a separate startup problem. Both files fit in
32 GiB but left only 73 MiB for a 116,838,400-byte helper mailbox. The
first measuring helper exited before readiness. On the repeat the new
check moved Qwen4's file to disk in 1.43 s and kept Flash-Next's file in
RAM. Qwen4 reload from that file was outside this check.

| Stop | Kept / held tokens | GiB | Copy s | Write s | Total stop s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash-Next after fill | 901,992 / 1,060,888 | 26.81 | 1.312 | 9.833 | 12.02 |
| Qwen4 | 114,968 / 115,092 | 5.12 | 0.042 | 1.903 | 2.65 |
| Flash-Next after return | 901,992 / 902,080 | 26.81 | 0.708 | 10.565 | 12.39 |

The 28 fill requests used 1,067,328 prompt tokens. Each stop reported
one successful write in the engine, session event and stop command.
The first write ran at 2.73 GiB/s. Flash-Next reloaded 135 snapshots
and 24 sessions in 10.3 s. The three latest 38,355-token prompts each
reused 38,336 tokens. The host restore counter rose by 38,336, 38,332
and 38,332 tokens. First tokens took 152, 149 and 147 ms. All 37 answers
were correct, with zero blocking reclaims and zero transfer failures.

The writer matched the byte estimate with and without snapshots. Host
checks covered insufficient space, replacement with room for 1.5 files,
disk overflow, a forced final write failure, a stalled save and a slow
save making progress. The cache contract, trace and selection tests and
release component tests passed. The offline suite passed 5,193 tests
with 172 skipped. The earlier capacity table describes the old admission
rule. This switch qualifies the Flash-Next path only. The default method
and standing Gate E restore check remain separate work.

### Step 8 review follow-up

The switch figures above predate these host-only changes. Each checked RAM folder on the shared-memory mount remembers the largest mailbox observed there. Subtract the difference between that size and the resident mailbox from the save budget, including any room recovered from the previous file. A first encounter with a larger topology can still displace a file. The startup check remains in place.

Use the last known block of each row for ranking. If a copy fails, bind the landed blocks and select complete prefixes again. Sync each 64 MiB of output to bound the remaining write at shutdown. The first switch above was limited by 225,498 host slots, even though the previous log named the folder. No available snapshot gives an empty result. A failed writer reports failure and the owner removes a partial file after the process group exits.

The host contract exercised a shared prompt across the oldest and newest rows and a failed copy in one of two rows. Both passed. A 65 MiB write issued two syncs, including the final sync. No further model start was used for this review.

29 December 2026: RSC44 waits for the Radiance 2.14.0 release (RUM79). The branch `node/rsc44-default` (73f4dc96a, local, on 2.13.0) passes the card-free suite; no card jobs until the lead clears them after the bump. Then: move it onto 2.14.0, keep the upstream port's park and reload code in place of the branch's own, recheck the capped layouts, run the full model switch, and open one pull request.

### Overlap default and standing restore check, 30 December 2026

The Radiance 2.14.0 stock lane at `521b3a8a4` (build `2c1262b81e64ecd4cd9f8bd4a5b5c38c`) used overlap on every production layout. Copy-all stays selectable. The 2.14.0 port already repairs the prefix links and indexes on park and reload. This check preceded the promotion of rad0150 for in-engine exchange parking.

After the timed start, Gate E starts a separate arm with 16,384 KV tokens on the cards and 4,096 MiB of host KV. It asks for a word, runs other prompts past the pool capacity, and asks the identical question again. All five returned the right answer and showed a positive change in the fresh restored-token counter. No move failed and no reclaim waited.

| Layout | Reused tokens | Restored tokens |
| --- | ---: | ---: |
| 27B | 4,096 | 4,096 |
| Flash-Next | 4,096 | 4,096 |
| Qwen4 | 4,928 | 4,912 |
| Glimmer | 4,096 | 3,952 |
| NemoChonk | 4,096 | 4,080 |

The comparison gate's `--full-switch` first learned the Flash-Next mailbox size. The production 27B then held 654,384 tokens across 26 conversations. With no disk overflow, shutdown kept 442,368 tokens and wrote 34,208,791,597 bytes of a 34,242,879,488-byte budget, limited by the mailbox reserve. Copy took 68 ms, writing took 12,004 ms, and the stop took 13.18 s. After Flash-Next answered, 27B restarted in 45.32 s. Conversations 23, 24 and 25 each restored and reused 24,576 tokens, computed 600 fresh tokens and answered the changed question correctly. These times describe this run only.

The four cache tests and the component suite passed. The card-free tools suite passed 7,213 tests with 178 skips.

## Taken over on 28 December 2026: two items around the same cache

Neither holds up the comparison that decides this item.

### Three recall prompts of the soak ([RSC32](../../completed/run-serving-configuration/RSC32.md)), with the next RAM-cache soak
- **Left:** segment 2, conversation 3: the value was 26 and the model said 2026, cold and restored; ask the question in another way or in chat form. Segment 2, conversation 0 and segment 3, conversation 9: the answers 48 and 14 were right, then the model went on and the scorer marked them down; cut the answer at the first role marker or special token and ask for the answer only. Put the scorer into the lab driver with a test for each case.
- **Done when:** the three are right under a justified scorer, or recorded as a limit of the model. None is an error of the cache: cold and restored gave the same text.

### A cache larger than card memory for one running conversation ([ENG10](../../completed/tuning-radiance-engine/ENG10.md))
- **Left:** first a real request that fits neither in card memory nor with the RAM cache; without one, close with no. Then the bound: missing bytes a step against the measured host rate of each card with everything else running. Agree the least speed, first token and capacity before any prototype. If it holds, a separate opt-in item, first on one card.
- **Known:** three-card 27B holds 1.44 to 1.60 million tokens on the cards. Upstream has the parts (`core/kvstream`), but the dense model does not offer them; a dense model reads every page each step, so better eviction does not lower the traffic. The outside work that suggested it is pinned in the page.
- **Resume:** such a workload exists.

## Change Log

- 2026-12-22T10:05:39.775310+00:00 (created-by): Created by bigcherry-3
- 2026-12-22T10:05:50.133468+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-22T10:15:20.468523+00:00 (updated-by): Updated: section:steps
- 2026-12-22T18:45:43.850124+00:00 (updated-by): Updated: section:code_samples
- 2026-12-22T19:10:26.161793+00:00 (updated-by): Updated: section:code_samples
- 2026-12-22T19:11:58.448103+00:00 (updated-by): Updated: section:notes
- 2026-12-22T20:33:38.791204+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-22T22:27:41.247233+00:00 (updated-by): Updated: section:notes
- 2026-12-23T01:21:24.990298+00:00 (updated-by): Updated: section:notes
- 2026-12-23T13:35:51.275804+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T13:46:58.600019+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T17:37:31.040153+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.106347+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.659754+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.048893+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.693681+00:00 (updated-by): Updated: section:notes
- 2026-12-28T06:20:42.121631+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-28T06:24:01.935127+00:00 (updated-by): Updated: section:description, section:detailed_solution
- 2026-12-28T08:21:17.051371+00:00 (updated-by): Updated: section:notes
- 2026-12-28T08:49:22.351985+00:00 (updated-by): Updated: section:notes
- 2026-12-28T08:49:52.704781+00:00 (updated-by): Updated: section:notes
- 2026-12-28T08:52:37.386588+00:00 (updated-by): Updated: section:notes
- 2026-12-28T09:16:27.158355+00:00 (updated-by): Updated: section:notes
- 2026-12-28T09:51:49.071273+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-28T10:35:18.453405+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:30:46.317740+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-28T11:35:31.923918+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:38:02.615479+00:00 (updated-by): Updated: section:notes
- 2026-12-28T11:53:46.576116+00:00 (updated-by): Updated: order=1, priority='P0'
- 2026-12-28T12:02:29.024562+00:00 (updated-by): Updated: section:notes
- 2026-12-28T23:40:34.939162+00:00 (updated-by): Updated (no visible changes)
- 2026-12-29T00:18:56.333748+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-12-29T00:19:21.767259+00:00 (updated-by): Updated: section:notes
- 2026-12-29T00:39:24.693750+00:00 (updated-by): Updated: section:notes
- 2026-12-29T10:24:20.593707+00:00 (updated-by): Updated: order=3, section:notes
- 2026-12-29T18:10:59.062751+00:00 (updated-by): Updated: section:notes
