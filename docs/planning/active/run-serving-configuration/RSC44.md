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

DESIGN FOR REVIEW (bigcherry-2 to bigcherry-3, 2026-12-24): linear-state checkpoints must last as long as the KV pages they resume.

Measured (NemoChonk tp3-xtx, installed release, RAM tier on): a 34816-token prefix returns in 1.0 s at once, and cold (0 cached) after 40 other 36K prompts although its pages reached host RAM (606720 tokens vram_to_host). The checkpoint store is a separate pinned host store of a fixed slot count, `--checkpoint-slots` = max-num-seqs x (retention hold + 1) = 48: sized for running sessions, not for the conversations the tier holds. Counters: 199 store_full and 450 retention drops, prefix_hit_cuts no_snapshot. 192 slots (16 sequences): still 61 store_full drops and the prefix still cold. So the tier holds pages nobody can resume. None of this is in VRAM; a slot is 30.19 MiB plus 12.58 MiB a rank of paged checkpoint state.

Rejected: a larger slot count. A fixed count is either too small for the tier or pins memory the tier could use; no count derived at plan time is equivalent, since conversation lengths are unknown and the worst case (one interval each) is far above the host room.

Proposal: one host budget, typed chunks.
- The planner gives the tier and the checkpoint store ONE byte budget (today's tier target plus the store).
- It is pinned once as chunks of one snapshot slot. A chunk is free, or holds one snapshot, or holds KV entries of ONE conversation. So freeing a conversation frees whole chunks (waste at most one part-chunk per conversation) and the split between pages and snapshots follows the traffic.
- A conversation is one unit for eviction: its pages and the checkpoints retention keeps for it. Under pressure: first apply today's retention (geometric backoff) to thin older checkpoints, then drop the least recently used conversation whole. Never drop the deepest checkpoint of a conversation whose pages stay; never keep pages that no checkpoint reaches.
- With the tier off, or on a model with no linear state, behaviour is unchanged. `--checkpoint-slots N` given explicitly keeps the separate fixed store.

Pseudocode:
  take(kind, conv): c = free chunk, or a chunk of conv with room (KV); if none: thin(all); if none: drop_conversation(LRU not running, not pinned by a save); retry
  drop_conversation(c): free its KV chunks, its snapshot chunks, its lookup keys
  invariant after every step: every host page chain of a conversation ends at or before one of its live checkpoints, or is freed.

Smallest disproving test (card-free, core/mem tests with the replay harness): 40 conversations of one size, a budget that holds all their pages and retained checkpoints; today some return cold, the design must reach all of them; with half the budget, exactly the oldest are cold and no page stays without a checkpoint. Then the card probe above: the returning prefix reports 34816 cached and the same text, VRAM per card unchanged.

Open questions for review: (1) can the chunked arena sit under tierexec's transfer jobs without changing them (they address entries by offset); (2) is conversation identity available (the store keys sessions by request id, so a conversation is a chain of prefix hashes); (3) disk save/restore reads slots and entries by index; (4) paged checkpoint state per rank: same budget on each rank or rank 0 only. Stop rule: if (1) needs a change to the transfer kernels or the wire, stop and take the smaller step of thinning plus whole-conversation eviction with a store sized from the same budget, and measure what it loses.

REVISION AFTER REVIEW (bigcherry-3, 2026-12-24). This supersedes the design above where they differ.

1. Order first, arena later. The measured losses are by eviction order, not count: a full store takes the least recently used snapshot even when it is a conversation's last one, and the pages all fit in RAM. Step 1 changes the order in reserve_checkpoint and marks the dead-page sweep on a store_full eviction. Step 2 splits one host budget between snapshots and pages once at start, the split chosen by replay with short conversations included. The chunk arena only if no fixed split is good enough.
2. No whole-conversation eviction: owner decisions D1 and D2 (docs/design/radiance-kv-cache.md, sections 5 and 11) shorten a conversation from its end to a position it can resume from.
3. Invariant: the kept chain ends exactly at a live snapshot, judged over VRAM and RAM together.
4. A snapshot slot is 30.19 MiB over all ranks; the 12.58 MiB is rank 0's part of it, not an addition.
5. Shared prefixes belong to many conversations, so storage is not grouped per conversation. Taking a slot may refuse, as today, when everything is pinned or in transfer.

Open on step 1: protecting every conversation's deepest and last-resumed snapshot fails the engine's own agent workload in mem_test (rewriting client with subagents recomputes 14.2 % past an unbounded store, 2.6 % today). Protecting at most half the store, most recently used conversations first, matches today on both default cases (2.1 % and 2.6 %) and improves the 8-slot case (45.7 % to 21.1 %), but cannot keep 41 idle conversations in 48 slots.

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
