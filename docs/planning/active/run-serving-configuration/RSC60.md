---
id: RSC60
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T23:17:34.583105+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Clear cached conversations only when a request needs the room

## Description

Each time a finished request is stored, the engine clears the prefix cache until a quarter of the KV pool is free (`Scheduler::trim_prefix_cache`, `total / 4`). It spares only the request that just finished. With the RAM cache off, what it clears is lost, although nobody needed the room yet.

Measured, qwen4-r9700-iq4r at 1,048,644 tokens, RAM cache off (RSC58 runs, 2026-12-25):

| Step | Tokens |
|---|---:|
| Long conversation in the cache | 952,872 |
| One other request, prompt | 54,148 |
| Over the 75 % line when it finishes | 220,549 |
| Cleared for that (`kv_dropped_tokens`, pressure) | 220,512 |
| Then unusable: past the last linear-state snapshot left, at 655,360 | 76,976 |
| Found again on the next turn | 655,360 |

The pool had room for both. The next turn took 54 to 134 s to its first token. All three arms (no helper, XTX helper, RX 6900 XT helper) lost the same amount. The rule is stock and is in every older source tree that was checked; it is not a 2.13 regression, not RUM76 and not the expert loan.

Why the rule exists, from the comment on it: a cache that owns the whole pool makes admission pay for clearing on every chunk, and a run of distinct large prompts gets stuck. Its replacement must keep both from happening.

### What each layout does today

From source and layout files. Only qwen4-r9700-iq4r was measured.

| RAM cache | Layouts | What the rule does |
|---|---|---|
| Off | qwen4-tp2-xtx-iq8r (main layout), qwen4-r9700-iq4r, flashnext-r9700, qwen27b-tp3-long-q8-bf16 | Loses data as soon as the conversations together pass 75 % of the pool: about 786,000 tokens on Qwen4, 393,000 on Flash-Next |
| On, with room | qwen27b-tp3-long-q8, nemochonk-tp3-xtx, flashnext-4gpu, glimmer15-tp2-xtx-iq8r | Drops from VRAM only what has its copy in RAM. Nothing is lost; the next turn pays a copy back |
| On, full | the same | A second pass also clears entries the full RAM cache refused. Those are lost |

The free quarter has a second use: a mixture-of-experts layout lends free KV memory to experts that do not fit. Keeping more conversations leaves less to lend, so decode speed must be checked.

## Steps

1. Before any code: the RAM cache trial for the Qwen4 layouts (RSC59, trial of `host-kv-mib: auto`). It removes most of the loss without a change to the engine. Record the same scenario as above with it on.
2. Part A, clearing ahead never loses data. Host tests first.
3. Part B, one clearing for the whole prompt at admission. A and B ship together: A alone brings back clearing on every chunk.
4. Part C, clear to a snapshot.
5. Card runs in Validation, old and new build.
6. Give the owner the table for the decisions in Notes, then the PR.

## Detailed Solution & Technical Design

### Part A: clearing ahead never loses data

The scheduler keeps asking for a free quarter after each finished request, through a new call, `trim_ahead`, which only drops entries whose RAM copy has landed.

- RAM cache on: as today while it has room. The free quarter stays, and with it the memory lent to experts.
- RAM cache on and full: the second pass over refused entries is not run. They stay in VRAM until a request needs the room.
- RAM cache off: nothing is cleared ahead.

`trim` and `evict_lru` do not change: they serve real demand and may lose data. `note_reserve` does not change either. The `overlap` method uses that number to decide how many copies to keep ready in RAM, and a smaller one would make it copy later.

### Part B: one clearing for the whole prompt

Production admits a prompt one chunk at a time: `prefill_room_gate`, which looked at the whole prompt, is off and its option was removed. With a full pool every chunk would then clear its own room (2,048 tokens are 512 entries, two rounds of 256).

At admission, after the prefix lookup, the scheduler works out the room for the whole remaining prompt plus one chunk and clears that once. The amount comes from the request, so no share of the pool is chosen by hand. It is not a gate: a prompt that still does not fit is admitted by the rules that apply today.

- The request's own hit is held during the clearing, and so are held entries of waiting requests.
- Lent memory counts as available, as in `available_blocks`. Clearing starts only beyond that, so experts give memory back before a conversation is lost.
- With replies running, the clearing is spread: at most 256 rounds of 256 entries a step, the limit that exists. The rest is taken at the next chunk.
- A running reply that grows still clears for itself (`ensure_from`). It asks for one chunk instead of 256 entries at a time, so that this is rare.

### Part C: clear to a snapshot

Only for models with linear state. Clearing takes a conversation from its end. Once it passes a snapshot, everything back to the snapshot before it is unusable, but it is collected only at a later step, so a second conversation can be cut for room the first has already given up.

After each round, collect the unusable tail and count it before the next round. In the measured case that is 76,976 tokens. Conversations are still taken in today's order, and the choice of which snapshots to keep stays as RSC44 decided.

### Where it lives

The rules go into the `kv-cache` component (`prefix_bc.cpp`), which already owns reclaim. The scheduler patch gets two calls. No new option: the comparison uses two builds.

### Predicted

- The measured case with the RAM cache off: at least 950,000 of 952,872 tokens found again, first token under 3 s instead of 54 s.
- Decode with the pool under 75 %: no change.
- Decode with the pool between 75 and 100 %, RAM cache off, experts that overflow: slower by up to the gain of the loan. Not predicted in ms; it is what the speed check is for.

## Code Samples & Guidance

```
# scheduler, after a finished request is stored (replaces the trim call)
trim_prefix_cache(spare):
    reserve = total / 4
    pc.note_reserve(group, reserve)              # unchanged: overlap's window
    short = reserve - free_of_carve
    if short > 0: pc.trim_ahead(spare, short)

# kv-cache component
trim_ahead(spare, n):
    if RAM cache off: return 0
    walk = resident entries, oldest first, not spared, not shared with a running request
    return reclaim(walk, n, may_evict = false)   # clean entries only, no pass over refused ones

# scheduler, admission, after the prefix lookup and before ensure_admission
if prompt tokens left > this chunk:
    need  = blocks(prompt end + one chunk) - blocks held by the request
    short = need - available_blocks()            # free plus lent
    if short > 0: pc.make_room(request, short, round limit)

# kv-cache component
make_room(request, n, rounds):
    hold the request's own chain
    freed = 0
    while freed < n and rounds-- > 0:
        got = evict(min(n - freed, 256))         # RAM copies first, then loss, as today
        if linear state: got += collect_unusable_tails()
        if got == 0: break
        freed += got
```

`collect_unusable_tails` is `sweep_dead_budget` returning the entries that left VRAM. It must keep its hash budget, because it runs on the scheduler's thread.

## Files

- `engines/radiance/components/kv-cache/engine/prefix_bc.cpp`, `prefix_members.inc`: `trim_ahead`, `make_room`
- `engines/radiance/patches/rad0082_kv_cache_method/patch.py`: the scheduler calls and the interface in `core/sched/mem_iface.h`
- `engines/radiance/components/kv-cache/tests/`: new cases; recorded traces that contain a clearing ahead change and are recorded again with the reason
- Engine files touched through the patch: `core/sched/scheduler.cpp` (`trim_prefix_cache`, admission, `ensure_from` loop)

## Validation

Host tests, each shown to fail on the old rule or on a broken version:

1. RAM cache off, pool 91 % full, another request finishes: no entry is cleared.
2. RAM cache on with room: the same entries leave VRAM as today.
3. RAM cache on and full: refused entries stay until a request needs room.
4. A prompt longer than the free room: cleared once at admission, by no more than the need plus one round; its own hit survives; no clearing at its later chunks.
5. 200 distinct prompts of 60 % of the pool, and eight waiting at once: all finish, none fails, no more preemptions than with the old rule. This is the case the quarter protects.
6. Linear state: room in an unusable tail is counted before a second conversation is touched.
7. The overlap window (`note_reserve`) is unchanged.

Card runs, old and new build in the order old, new, new, old. One start each, 512 generated tokens, texts compared:

| Run | Layout | What it shows |
|---|---|---|
| The measured case | qwen4-r9700-iq4r, RAM cache off | Tokens found again and first token on the next turn |
| Decode at 50 % and 90 % of the pool | the same, no helper | The cost of lending less to experts |
| Eight distinct 54K prompts on a full pool, one reply running | the same | First token, and the longest gap in the running reply |
| The same three | qwen4-tp2-xtx-iq8r | The main layout |
| Decode and first token, RAM cache on | flashnext-4gpu, qwen27b-tp3-long-q8 | No change expected |

Report pool use before each measured request and the tokens it adds. Only the first request after a fill meets a full pool with the old build.

Pass: the prediction for the measured case holds; no decode, first-token or gap figure is slower than the old build beyond the old build's own spread. The 90 % decode row is the exception: if it is slower, it goes to the owner (Notes) and nothing ships before the answer.

## Effort & Risk

M. Main risks:

- Distinct large prompts getting stuck, which the quarter prevents today. Host test 5 covers it, and part B is required for that reason.
- Gaps in running replies from clearing on the scheduler's thread. The round limit stays, and the card run measures it.
- Less memory lent to experts on layouts without a RAM cache.
- RUM76 (`rad0136`) changes when lent memory comes back at admission, at the same place in the code. Whichever lands second is measured on top of the other.

## Standards

- arch-standards
- observability-standards

## Acceptance Criteria

- With the RAM cache off, a conversation is lost only when a request needs its room.
- With it on, clearing ahead never loses an entry.
- All host tests and card runs above pass, or the owner has decided the 90 % decode row.
- No share of the pool, model name or new option is added.
- `kv_dropped_tokens` still names every loss and its reason.

## Notes

### What the owner must decide

1. RAM cache on for qwen4-tp2-xtx-iq8r. It is a main layout, so it changes only on the owner's order, with the numbers from step 1. Recommended if decode is level: a cleared conversation then comes back from RAM.
2. Only if decode at 90 % of the pool turns out slower: keep the conversations, or keep the quarter free for experts, on layouts without a RAM cache. Recommended: turn the RAM cache on there, which gives both, because part A then keeps clearing ahead without loss.

The layouts with the RAM cache on need no decision unless the check shows a change.

Design only. No code has been written and no prediction has been tested. Related: RSC44 (cache design, snapshot order), RSC53 (largest cache without a speed cost), RSC58 (the runs), RSC59 (RAM cache size as a default).

## Change Log

- 2026-12-24T23:17:34.583105+00:00 (created-by): Created by agent
- 2026-12-24T23:18:22.292694+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
