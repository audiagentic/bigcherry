---
id: RSC44
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-22T10:05:39.775310+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: L
priority: P1
---

# Conversation KV cache on every model: one ranked method, minimum of window plus the largest request

## Description

Owner, 2026-12-22: the KV cache must work on every model. RAM holds only what VRAM has evicted, plus a rolling window copied ahead so VRAM evicts at once. Recent conversations must stay usable, also with a small RAM tier. Features, ranking and proofs: docs/design/radiance-kv-cache.md. Method lead: codex-rum64-212. Engine and rollout: bigcherry-3. NemoChonk: codex-nck13.

## Steps

0. Done 2026-12-22: owner accepted D1 to D3 of the design.
1. Replay that can prove F2 to F7 and F5b: conversation sizes in tokens per model, real snapshot spacing, parallel requests, copies that take time; record the shape of real traffic (lengths, arrivals, shared prefix lengths; no content). Diagnose why the first ranking attempt lost blocks. (codex-rum64-212, bigcherry-3; card-free)
2. Conversation rows: returned state, its lapse, rewritten and branching chains. Card-free tests. (bigcherry-3)
3. Victim order in the mechanism and the admission rule, behind the method interface; copy-all and overlap traces unchanged; decision time at 226,000 entries. (codex-rum64-212 rule, bigcherry-3 plumbing; card-free)
4. Snapshots ranked and sized for the conversations held. (bigcherry-3; card-free)
5. RAM size: minimum in bc-serve auto, start line with window, minimum and history; sizes for every model. (bigcherry-3; card-free, then one start per model)
6. Stop, save and swap: moved to RSC38 (bigcherry-4, lead's decision 2026-12-23), starting from the draft on node/rsc38-save-vram. Using the ranking there is later work, after the method is registered.
7. Card check per model (F1, F3, F7 to F9); enable each as it passes; one default for all; remove copy-all and unused methods.

## Detailed Solution & Technical Design

See docs/design/radiance-kv-cache.md. One method (overlap) on every model, a victim order by conversation (one-off before returned, then least recently used, ends before starts) applied at every place an entry can be lost, snapshots kept with the conversations they resume, and a RAM minimum of the window plus the largest request. No new setting and no model name in the engine.

Linear-state checkpoints and the pages they resume (2026-12-24, reviewed by bigcherry-3).

Measured (NemoChonk tp3-xtx, RAM tier on): a 34816-token prefix returns in 1.0 s at once, and cold (14.3 s) after 40 other 36K prompts although its pages reached host RAM. The checkpoint store, a fixed 48 slots, had evicted its snapshots; with 384 slots it returns in 1.0 s with the same text. The store evicts by age alone, so idle conversations lose their last snapshot first. A larger fixed count is not the answer.

Step 1 rule: a full store evicts the snapshot that costs the fewest tokens per idle time (gap to the next live snapshot below it on its chain, over the time since its last use). Idle conversations keep their deepest snapshot, when losing it would cost more than half of it, only in slots the running sessions do not need. Each snapshot lists the snapshot keys below it, because conversations with one system prompt share the early ones. mem_test at 40 slots, scratch build: 2.5 % plain and 2.7 % with a rewriting client (limit 3 %, today 2.1 and 2.6 %). The card pass condition at 48 slots: the returning prefix reports at least 32768 cached and gives the same text.

Step 2, size: snapshots and pages from one host budget split once at start, the split chosen by replay with short conversations included (a snapshot costs about as much RAM as 3000 tokens of KV). Invariant: the kept chain ends exactly at a live snapshot, over VRAM and RAM together. No whole-conversation eviction (owner decisions D1, D2). A chunked arena is not planned unless no fixed split is good enough.

`--checkpoint-slots` with a count of its own works only outside bc-serve today: a managed start refuses any count but its own.

STEP 2 DESIGN, size (bigcherry-2 to bigcherry-3, 2026-12-24).

Why: served run with rad0135 at 48 slots (NemoChonk tp3-xtx, 12 conversations of ~36K, 30 one-offs, 4 at once): 0 of 12 returns cached, with the patch off and on. The store is sized for running sessions only (max-num-seqs x retention hold), while the cache holds far more conversations: VRAM 1048656 tokens plus a host tier of 15608 MiB (1573056 tokens). Host room after consumers was 83076 MiB.

Rule: the snapshot store holds, on top of what running sessions need, as many bytes as the cache it serves holds in pages.
  idle_slots = cache_bytes / slot_bytes, cache_bytes = host tier target + the paged VRAM KV in host bytes (pool tokens x host bytes per token)
  want_slots = planner's running want + idle_slots
  short of room: idle store and tier take equal shares of what the floor leaves
No count is chosen by hand: both sizes are measured plan figures. Meaning: one snapshot per s/p tokens of cache (slot bytes over bytes per token, about 3040 here). Why equal bytes: for conversations of length L, a budget split between pages (L x p each) and one end snapshot (s each) holds the most at split L*p : s, unknown at start; half and half holds at least half that most for every L.

For NemoChonk: about 530 slots for the tier and 350 for VRAM, ~26 GiB pinned, within the room.

Where: serving ledger (ledger.cpp host_ledger) as calibration.checkpoint_share = "resumable", used when the host tier is on and the model keeps linear state. Off by default: "want" stays the default, so no shipped layout changes; the NemoChonk layout opts in with host-kv-mib auto after its served run.

Risks to check: pinning ~26 GiB at start (time, amdgpu pin cap); --prefix-cache-save writes used snapshots on stop (12 GiB took 33 s today; bc-serve's stop grace is 60 s); paged checkpoint state per rank.

Tests: card-free ledger cases (room ample: want + idle; room short: equal split; tier off or no linear state: unchanged). Card: the 12+30 run, with every return cached and the same decode at 1/4/8.

Questions: (1) is one end snapshot per idle conversation the right unit with rad0135's order, or should idle_slots carry the retention hold; (2) VRAM KV counted as above, or host tier only.

## Code Samples & Guidance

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

## Effort & Risk

Large. Risks: the first ranking attempt failed for an undiagnosed reason; snapshot models may need more snapshot memory than the host has; the minimum is large for long presets (about 38 GiB for 27B at 819,200 tokens); no recorded traffic exists to judge the ranking.

## Standards



## Acceptance Criteria

Every model in use runs the same method with a RAM tier at least the design's minimum, or says at start how far short it is; F1 to F10 pass for each; copy-all is removed; no decode or prefill regression beyond the baseline's spread.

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
- 2026-12-23T17:30:34.527704+00:00 (updated-by): Updated: section:detailed_solution
