# Conversation KV cache: features and design

Status: not yet built; reference design, 2026-12-22, decisions D1 to D3 made. Plan: RSC44. The engine seam, the methods and their safety invariants are in
[radiance-kv-cache-methods.md](radiance-kv-cache-methods.md) (RSC30); this page says what the cache must do, which part
decides what, and where the code does not yet do it.

## 1. Purpose

A conversation that left VRAM comes back without being prefilled again. VRAM works as if there were no RAM cache: it
evicts at once and never waits for a copy in ordinary running.

## 2. What is in RAM

```
VRAM   [ entries in use ...........................| next to be evicted ]
                                                      | copied ahead, in the background
RAM    [ window: copies of the next to be evicted ][ history: only copy of evicted entries ]
```

| Part | Holds | Size |
|---|---|---|
| Window | Copies of the entries next to leave VRAM | The room the scheduler promises admissions; no setting |
| History | The only copy of entries that left VRAM | Everything else |
| Surplus | A copy left behind when an entry was used again in VRAM | Whatever is free; given up first |

Each entry is held once, apart from the window and surplus. This is the `overlap` method. `copy-all`, the default on
every model but Qwen3.8-27B, copies everything published and so holds duplicates of VRAM; it goes once `overlap` with the
rules below is qualified everywhere.

[Window sizing](../reference/engines/radiance/SETTINGS.md#overlap-window) uses the greatest scheduler reserve
across cached groups, converting each quarter-pool block count to whole entries before comparing. Percentage requests
use the common paged token capacity across ranks. MiB requests use the actual host slot size after replicated groups
are shared. Snapshot memory is separate. The same target guides surplus reuse, the front shortage check and host
victims. Free slots may hold additional copies. The explicit `all` choice resolves to copy-all before admission because
a full overlap window would still apply the history ranking and discard ties.

The default window as built: `clean_front` counts the copied entries at the front of the VRAM eviction list, and copies are
issued from there on until it reaches the reserve. The RSC30 draft's example for 27B on three cards is 2,048 tokens,
about 96 MiB.

## 3. Size

**Minimum: window + the largest request** (the configured maximum context), in entries. Snapshot slots are a separate
store and must also exist (section 6).

For Qwen3.8-27B, from a recorded tier of 34.34 GiB holding 734,800 tokens (about 49 KiB a token):

| Maximum context | Largest request in RAM |
|---|---|
| 262,144 | about 12.3 GiB |
| 819,200 (long preset) | about 38.3 GiB |

`host-kv-mib: auto` takes the larger of this minimum and its present rule (1.5 x the VRAM KV), capped by what the host
can spare. Where the host cannot spare the minimum the engine starts, logs the shortfall in tokens, and keeps starts of
conversations rather than whole ones (decision D1).

RAM is overflow, not a second copy of everything: the conversation in use is in VRAM, so this minimum holds one more of
the largest size beside it. When both have left VRAM, the protected one is kept and the other keeps as much of its start
as fits.

The start line states window, minimum and history in tokens.

A conversation's size is not estimated: its row holds the chain of entries it has published. Only the minimum assumes a
size, the configured maximum context. A conversation that does not fit is **kept in part**, from its start, down to a
position it can resume from (section 6); a return computes only what was cut.

## 4. Conversations

A **conversation** is one row the tiers already keep (`IdleTiers::note_session`): the chain of entry keys from the first
block to the last published one, with its last use and the client's label.

- A row is a **returned** conversation once a later request reused a part that belonged to it alone, past the last point
  it shares with any other row. A shared system prompt therefore marks nothing as returned, and a client that rewrites
  its last message still counts.
- A request that extends a row replaces it. One that branches (a subagent, an edited turn) is a second row; the shared
  entries are held once and stay while either row needs them.
- A row used once is **one-off** until it returns.
- The returned rank **lapses** once RAM has taken in as many new entries as it holds since the row was last used; the row
  then ranks by last use among the one-offs, and a later return gives the rank back. Without this, chats that returned
  once and went quiet would hold RAM while each new chat pushed out the one before. The measure is the tier's own
  capacity, as `overlap` already uses to halve its reuse counts, so there is no constant to set. A chat paused for longer
  than that intake loses its protection.

Today the row is bookkeeping only: it does not decide what is kept, and it replaces an older row only when the new chain
contains the whole old one.

## 5. What is given up, and in what order

VRAM eviction is unchanged: least recently used, a chain's end before its start. Ranking applies where something is
**lost**, which is on the RAM side.

1. A conversation leaving VRAM **always gets into RAM** (decision D2), as much of it as fits without breaking rule 3.
2. Room comes from, in order: surplus copies; ends of one-off conversations, least recently used first; ends of returned
   conversations, least recently used first.
3. The most recently used returned conversation (rank not lapsed) is kept whole. The minimum size in section 3 is what
   makes this possible.
4. A conversation is shortened from its end, down to a position a request can resume from (section 6). Only entries no
   other row needs are removed.

With only one-offs in RAM, the oldest one-off goes. A new chat is a one-off until its second turn, so a burst of one-offs
larger than the room they have can remove it; that is the price of keeping returned conversations.

### Every place an entry can be lost

| Where | Today | Required |
|---|---|---|
| RAM full as an entry leaves VRAM (`PrefixCache::admit`) | Kept only if reused strictly more often than the oldest; a tie drops the newcomer | Rules 1 to 4 |
| Room for a window copy (`plan_writeback`) | Drops the longest-gone host-only leaf | Victim by rank |
| Allocation that finds an uncopied entry (`evict_lru`) | Lost | Rare with a full window; counted, and reported per class |
| Trim refused by a full tier (`trim_sparing`, second pass) | Evicted | Victim by rank, or remove the pass if rule 1 makes it unreachable |
| Expert loan borrows VRAM (`drop_clean`) | Drops copied entries, emptying the window; uncopied stragglers are lost | Unchanged; measure the loss on helper layouts |
| Snapshot store full (`reserve_checkpoint`) | Least recently used snapshot goes | By rank; never the last one of a kept conversation |
| Time limit (`prefix-cache-ttl`) | Expires by age | Unchanged; off unless set |
| Release or reset by request | Removed | Unchanged |
| Graceful stop with a save file | `copy-all`: saved from RAM. `overlap`: VRAM-only entries are missed | Section 7 |

## 6. Snapshots

A model with recurrent state, or a drafter whose window rides in the checkpoint slots (27B), can resume only at a
snapshot. Entries past the deepest surviving snapshot are of no use.

- A conversation counts as kept only if it has a snapshot at or below the kept length.
- Shortening cuts to a snapshot position, never between two.
- Slots are sized for the conversations RAM can hold, not only for the sessions that run at once. The present count is
  sessions x (snapshots the retention policy holds + 1) (`checkpoint_slots_want`), 72 on the 27B layouts recorded in
  `docs/evidence/2026-12-09-eng18-memory`, and it caps how many conversations can resume.
- Snapshot memory is part of the minimum size.
- Size (RSC44 step 2): what running sessions need, plus half the bytes of the cached pages in VRAM and RAM. When RAM is
  short, the tier and those extra slots take equal shares. At that size the replay finds the least recently used order as
  good as an unlimited store.

## 7. Stop, restart and model swap

Owner rules (RSC38):

1. At unload all VRAM cache moves to the RAM cache. At load nothing is restored to VRAM; requests pull what they need.
2. A cache that does not fit in RAM is dropped or saved to disk, by option.
3. Loading a saved cache removes the disk copy. A crash after that loses it.
4. Several mid-sized models keep their caches in RAM at once.

Order for a save or a swap when room runs out: the ranking of section 5, start first, from the same code that picks a
victim in RAM, not a second ordering. One log line per conversation:
kept, shortened or dropped, with its size.

## 8. Which part decides

| Part | Decides | Does not |
|---|---|---|
| `PrefixCache` (mechanism) | Index, prefix closure, conversation rows and their class, the victim order, snapshots | Choose a policy |
| `CacheMethod` (`components/kv-cache`) | Window size, what to copy, whether an entry leaving VRAM is admitted | Touch memory or rows |
| `IdleTiers` | Slots, transfers, restore, verify, save and load | Decide what is lost |
| `bc-serve` | RAM size from the measured plan and the host's room | Anything per entry |

The victim order belongs to the mechanism because only it has the rows and the tree. It keeps the rows in an ordered set
by (returned, last use) and takes the deepest removable entry of the lowest row, so a decision does not scan entries.
The method interface gains one question, "does this method rank by conversation", so `copy-all` and `overlap` keep their
recorded behaviour. Cost must be measured at 226,000 entries, with the scheduler lock held.

No new setting. No model name in the engine: each layout states only the method and the RAM size in its configuration.

## 9. Features and how each is proved

| # | Feature | Pass | Proof |
|---|---|---|---|
| F1 | VRAM does not wait for RAM | Under steady load, under 1% of entries leaving VRAM have no copy (about twice the 0.31 to 0.54% the card-free carousel measured for `overlap`, `docs/evidence/2026-12-01-rsc30-overlap`; to be confirmed on cards) | `front_clean` / `front_unclean`, card run |
| F2 | An entry is held once | RAM duplicates no more than window plus surplus | Replay |
| F3 | The minimum holds the largest request | A maximum-length conversation pushed wholly out of VRAM returns whole | Replay, one card run per model |
| F4 | The newest departure is kept | The last conversation to leave VRAM is in RAM, whole when it fits beside the one of rule 3, at any one-off load | Replay |
| F5 | One-offs do not remove a chat in use | A returned conversation among one-offs loses nothing while it fits | Replay |
| F5b | Quiet chats give way to new ones | After a day of returned chats, a new long chat that pauses once before its second turn is still there, though one-offs and other new chats arrived meanwhile | Replay: yesterday's returned chats with today's new long chats; a new long chat with one pause |
| F6 | Older conversations degrade from the end | No kept conversation is missing a middle or a start | Replay invariant |
| F7 | A kept conversation can resume | It has a snapshot at or below its kept length | Replay with real snapshot spacing, card run on a hybrid model |
| F8 | Replies are unchanged | Same reply at temperature 0 as without the cache; RAM verify clean | Card run |
| F9 | No speed cost | Decode step and cold prefill within the baseline's spread | Card A/B |
| F10 | Stop and swap keep what fits | Return after restart shows cached tokens above zero | Card run, Gate E |

## 10. Not yet known

- The replay harness uses abstract block counts, one request at a time, instant copies, and barely models snapshots or
  loans. No real traffic has been recorded.
- A first attempt at ranking by conversation in the real tier code still lost blocks of a long chat among one-offs in 15
  to 85% of checks, at RAM sizes up to VRAM's (several of them below the minimum above). The cause is not diagnosed.
- Entry sizes and minimums for Flash-Next, Glimmer, Qwen4 and NemoChonk.
- How much an expert loan empties the window on helper layouts.

## 11. Decided

Owner, 2026-12-22.

| | Question | Decision |
|---|---|---|
| D1 | The host cannot spare the minimum | Start, warn, keep conversation starts |
| D2 | A conversation leaving VRAM when RAM holds only returned ones | It gets in; the least recently used returned one is shortened |
| D3 | Protect more than the latest returned conversation whole | No: rank order and history size do it |
