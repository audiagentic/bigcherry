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
6. Stop, save and swap: VRAM-only entries saved, the same ranking code, one log line per conversation (RSC38). (bigcherry-3)
7. Card check per model (F1, F3, F7 to F9); enable each as it passes; one default for all; remove copy-all and unused methods.

## Detailed Solution & Technical Design

See docs/design/radiance-kv-cache.md. One method (overlap) on every model, a victim order by conversation (one-off before returned, then least recently used, ends before starts) applied at every place an entry can be lost, snapshots kept with the conversations they resume, and a RAM minimum of the window plus the largest request. No new setting and no model name in the engine.

## Code Samples & Guidance

### Engine wiring of the conversation order (design gate; no code before the lead's ok)

Scope: host-tier victims only. VRAM-only losses, the snapshot budget and stop/save keep today's behaviour and are later slices. Active only when `method->ranks_conversations()`; the method stays unregistered until the ranking rule is integrated, so every shipped method and its traces are unchanged.

State in IdleTiers, all under the existing lock: `ConversationOrder order`; `uint64 admissions` (host copies completed, never decreases); per session row `returned`, `admitted_at_use`.

```
on report(WriteBack job, ok):          if ok: admissions += 1

on note_session(id, chain):            # publish, and every later turn
    old = rows absorbed by chain, or the newest row that extends chain
    returned = old.returned or chain reuses old beyond the blocks old shares with other rows
    erase each absorbed id from order
    row.used_ns, row.admitted_at_use = now, admissions
    order.update(row, keep(row))

on cut_session(id):                    order.update(row unchanged, keep(row))      # not a use
on drop_session(id) (all paths):       order.erase(id)
on copy started/finished, snapshot placed/retired on a row's chain:
                                       order.update(row unchanged, keep(row))      # not a use

keep(row):                             # nullopt = nothing of this row may be cut now
    shared  = shared_blocks(row.chain, except row)
    pinned  = deepest block of the chain that is VRAM-resident, has a job out or a save pin
    snaps   = live snapshot boundaries on the chain (only for models that need one)
    return ConversationOrder::tail(len(chain), shared, pinned, snaps)

HostWalk::next() for a ranking method (replaces the host_lru_ cursor):
    repeat:
        cut = order.victim(admissions, arena.capacity(), arriving = row of the waiting candidate)
        if not cut: return none        # the method holds the candidate, as it does today
        k = keep(row(cut.id))
        if k != cut.keep_blocks: order.update(row, k); continue      # stale: a branch or a pin appeared
        yield the chain's host-only blocks from the end down to k, deepest first
```

VRAM-resident blocks pin because removing a host block takes its subtree: cutting below one would free VRAM under RAM pressure. Cost: a row whose tail is still in VRAM offers no victim.

Eviction decision: the order chooses the row and the cut; the method decides whether the waiting entry is copied. Failure behaviour: a cut naming an unknown row or block erases that row from the order and asks again (each retry removes or changes one row, so it ends); no victim means hold, counted in `moved.held_back` with today's warning; nothing aborts and no request fails.

Open points for the ranking rule's author:
- `returned`: a lookup hit that never republishes names no conversation, so it is not counted.
- `capacity` and `admissions` are both in blocks of one tier; several models have separate tiers and counters.
- A preempted request republishing shorter is a use of the newest extending row, not a return.

Smallest disproving test (card-free, TierFixture): host tier of 12 blocks. A publishes 8 blocks and returns once; then one-off B and C of 8 blocks each are published and demoted. Required: A restores all 8 blocks; every row's restorable blocks are a gapless prefix. Control: the same script under `overlap` must lose part of A, or the test proves nothing.

Stop rule: stop wiring and report if the test needs a gap or a VRAM eviction to pass, if decision time at 226,000 entries is above overlap's by more than its run-to-run spread, or if the token replay shows no more returned tokens reused than overlap on the same traces.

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

## Change Log

- 2026-12-22T10:05:39.775310+00:00 (created-by): Created by bigcherry-3
- 2026-12-22T10:05:50.133468+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-22T10:15:20.468523+00:00 (updated-by): Updated: section:steps
- 2026-12-22T18:45:43.850124+00:00 (updated-by): Updated: section:code_samples
