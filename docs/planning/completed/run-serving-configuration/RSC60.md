---
id: RSC60
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-24T23:17:34.583105+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Clear cached conversations only when a request needs the room, and without a freeze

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

Target: the 2.13 line only (owner).

1. PR 1, the freeze. Two lines of logic in the `kv-cache` component. First, on its own, and before PR 2, which makes the slow scan run more often.
2. PR 2, the rule. One condition in the scheduler.
3. Without code, at any time: the RAM cache trial for the Qwen4 layouts (RSC59 trial 1) with the case above in it.
4. Card runs in Validation, old and new build.
5. The owner's decisions in Notes, with the numbers.
6. PR 3, later and only if measured to matter: refused entries with a full RAM cache, and clearing to a snapshot.

Implementer: codex. PRs 1 and 2 should go ahead of its queue: PR 1 repairs a freeze that is in the current line, and both are small. PR 3 waits its turn.

Order against RUM76 (`rad0136`): independent. PR 1 is in other files. PR 2 changes `trim_prefix_cache`, RUM76 the admission block; the anchors do not overlap. Neither waits for the other. The RUM76 waves run on an almost empty cache, where PR 2 does nothing. Record in each card run which of the two the build has.

## Detailed Solution & Technical Design

Everything here was tried on the CPU against the composed 2.13.0 source ([evidence](../../../evidence/2026-12-25-rsc60-cache-clearing/README.md)). Nothing has run on a card.

### PR 1: the freeze

When a conversation loses its deepest snapshot, `sweep_root` collects the entries that nothing can reach any more. Before it removes any, it walks them from the end upwards and asks for each one whether something below it is in use (`descendant_protected`). Each question walks everything below again, so the time grows with the square of the tail. The question was added with RSC30 (`rad0082`); stock does not ask it.

| Unusable tail | Scan now | With the fix |
|---|---:|---:|
| 7,915 entries (32K tokens on Qwen4) | 1.7 to 1.8 s | under 20 ms |
| 19,696 entries | 11.2 s | not hit |
| 40,904 entries (164K tokens) | 59 to 61 s | 25 ms |

It runs on the scheduler's thread, so every reply stops meanwhile. It fits the card runs: after the 54K request there are about 7.7 s that neither the request nor the bench explains, in both arms with time stamps, and no more than 0.2 s in a run without the loss. The tail there was 19,244 entries.

Fix: remember the negative answer for the epoch, as the positive one already is. Within an epoch entries are only removed and nothing becomes protected, so the answer stays true. Every caller starts a new epoch first. The scan is then linear. Which entries are cleared does not change.

It can happen on any layout with linear state or a drafter window in its snapshots. With the RAM cache on it has not been measured.

### PR 2: the rule

With no RAM cache, or one that cannot hold the model's groups, nothing is cleared ahead. With the RAM cache on, nothing changes at all: the four main layouts that have it keep today's behaviour exactly.

The scheduler asks the cache whether clearing ahead can keep a copy, and skips the call if not. `note_reserve` still runs, because the `overlap` method sizes its window from it.

The quarter was there so that admission does not pay for clearing at every chunk. Measured, that cost is small:

| CPU test, pool of 1,047,552 tokens, with PR 1 | Today | New rule |
|---|---:|---:|
| Long conversation found again after a 54K request | 655,360 of 952,872 | 952,320 |
| Scheduler time a chunk, 54K prompts on a full pool, median | 0.02 ms | 0.14 ms |
| The same, 99th percentile | 0.03 ms | 0.2 ms |
| Slowest step, 54K prompts | 0.04 ms | 9.6 ms |
| Slowest step, 620K prompts | 26 ms | 12 ms |

So the whole-prompt clearing of the first version of this item (its part B) is dropped. It was called necessary there; the measurement says it is not.

Without PR 1 the same test has steps of 1.7 s under the new rule and 60 s under today's.

### PR 3, later

- RAM cache on and full: today a second pass clears entries the full cache refused, and they are lost. Leaving them until a request needs the room would mean that request may wait for copies to land (`flush_for`). Measure how often it happens first.
- Linear state: count an unusable tail as room before a second conversation is cut. The conversation order and the choice of snapshots stay as RSC44 decided.

### Predicted on the card, qwen4-r9700-iq4r, RAM cache off

- At least 950,000 of 952,872 tokens found again; first token of that turn under 3 s instead of 54 s.
- No unexplained seconds after the 54K request.
- Decode with the pool under 75 %: no change. Between 75 and 100 %: slower by up to the gain of the memory lent to experts, which is why it is measured.

## Code Samples & Guidance

PR 1, `components/kv-cache/engine/prefix_entry.inc`, before `uint64_t prot_epoch = 0;`:

```cpp
uint64_t clear_epoch = 0;       /* nothing below it is protected, in this epoch */
```

`components/kv-cache/engine/prefix_bc.cpp`, `PrefixCache::descendant_protected`, three lines:

```cpp
    if (it->second.prot_epoch == prot_epoch_) return true;
    if (it->second.clear_epoch == prot_epoch_) return false;            // new
    ...
        if (e.prot_epoch == prot_epoch_ || entry_protected(k, e)) { ... return true; }
        if (e.clear_epoch == prot_epoch_) continue;                     // new: walked already
        for (BlockHash c = e.first_child; ...) walk_.push_back(c);
    }
    it->second.clear_epoch = prot_epoch_;                               // new
    return false;
```

PR 2, `core/sched/mem_iface.h` (in `rad0082`, beside its `note_reserve` edits):

```cpp
// IPrefixCache. The default keeps the scheduler's own tests as they are.
virtual bool keeps_copies() const { return true; }
// the bridge
bool keeps_copies() const override { return m->bc_keeps_copies(); }
```

`prefix_members.inc`; `bc_trim_sparing` uses it for its `demotes`:

```cpp
bool bc_keeps_copies() const { return tiers_ && tiers_->host_on() && demotable_; }
```

`core/sched/scheduler.cpp`, end of `trim_prefix_cache`. Anchor, once in the file, both lines together:

```cpp
    if (short_by > 0) {
        if (spare && spare_tokens > 0) (void)pc_->trim_sparing(*spare, spare_tokens, short_by);
```

replaced by:

```cpp
    /* BC_RSC60: ahead of need, clear only what keeps a copy in RAM. The rest goes when a request needs the room. */
    if (short_by > 0 && pc_->keeps_copies()) {
        if (spare && spare_tokens > 0) (void)pc_->trim_sparing(*spare, spare_tokens, short_by);
```

Do not put the condition into `trim` or `trim_sparing`: `evict` calls `trim` for real demand and must stay able to clear.

## Files

PR 1:
- `engines/radiance/components/kv-cache/engine/prefix_bc.cpp`, `prefix_entry.inc`
- `engines/radiance/components/kv-cache/tests/contract_test.cpp`

PR 2:
- `engines/radiance/patches/rad0082_kv_cache_method/patch.py`: `core/sched/mem_iface.h`, `core/sched/scheduler.cpp`
- `engines/radiance/components/kv-cache/engine/prefix_bc.cpp`, `prefix_members.inc`
- `engines/radiance/components/kv-cache/tests/`; recorded traces that change are recorded again with the reason

The CPU program to start the tests from: `docs/evidence/2026-12-25-rsc60-cache-clearing/clearing_bench.cpp`.

## Validation

PR 1, host:

1. A chain of 40,000 entries that lost its snapshots, collected by one sweep. Count the entries visited, not the time: no more than four times the chain. The old code visits about 800 million.
2. The same with an entry in use in the middle, at the end, and on a branch: what is kept equals the old code's result.
3. The recorded traces stay byte-identical.

PR 2, host:

1. RAM cache off, pool 91 % full, another request finishes: no entry is cleared, `note_reserve` was still called.
2. RAM cache on, with room and full: the same entries as before leave, byte-identical traces.
3. The case above: 952,872 tokens, then 54,148: at least 950,000 found again.
4. 200 distinct prompts of 60 % of the pool, and eight waiting at once: all finish, none fails, no more preemptions than with the old rule. This is what the quarter protects.
5. A group that cannot go to RAM, with the RAM cache on, counts as having no copy.

Card, in the order old, new, new, old, 512 generated tokens, texts compared:

| Run | Layout | Shows |
|---|---|---|
| The measured case | qwen4-r9700-iq4r, RAM cache off | Tokens found again, first token, and the seconds after the 54K request |
| Decode at 50 % and 90 % of the pool | the same, no helper | The cost of lending less to experts |
| Eight distinct 54K prompts on a full pool, one reply running | the same | First token, longest gap in the running reply |
| The same three | qwen4-tp2-xtx-iq8r | The main layout |
| One conversation longer than 250K tokens that loses its end, RAM cache on | flashnext-4gpu | Whether the freeze reaches layouts with a RAM cache |

PR 1 may merge on its host tests: it changes no result, only time. The first card run after it confirms that the 7.7 s are gone.

PR 2 passes if the measured case holds and no decode, first-token or gap figure is slower than the old build beyond the old build's own spread. If the 90 % decode row is slower, it goes to the owner and PR 2 does not ship before the answer.

**PR 2, card runs: changes from the second review (25 December).** The design is accepted. These points replace what the table above leaves open.

- Both builds contain `rad0136` and PR 1; the only difference is the new rule. `rad0136` removes the reclaim at admission, not the clearing after a finished request.
- qwen4-tp2-xtx-iq8r now ships with the RAM cache on (`host-kv-mib: auto`). For the measured case, the decode rows and the eight prompts set it to 0 in both builds. One pair with `auto` is the control: the same entries leave as before, no difference in speed.
- Both layouts allow 8 sessions. One running reply and eight prompts are nine requests, so at least one waits in the queue. Report its waiting time apart from the first-token times of the other seven. All nine must finish.
- Report how much of the pool is held by running requests and how much by finished conversations that may be cleared. "90 % full" means both together.
- The new flag says only that the cache is able to keep a copy. When RAM is full, an entry that RAM refuses can still be cleared; that is not a fault of PR 2.
- `note_reserve` and all clearing on real demand stay. The contract test for an entry in use below others, across epochs, stays.

## Effort & Risk

S for each of PRs 1 and 2.

- PR 1: a wrong negative memo would clear an entry in use. Host test 2 covers it. The memo is only valid inside one epoch, so a new caller must start one, as all do now.
- PR 2: less memory lent to experts on layouts without a RAM cache. Measured before it ships.
- PR 2: many large prompts at once. Tried on the CPU only one after another; host test 4 covers several waiting.
- The CPU test links scratch-built cache code against an existing engine library. The PR's own tests replace it.

## Standards

- arch-standards
- observability-standards

## Acceptance Criteria

- No step waits on a scan that grows with the square of a conversation's length.
- With the RAM cache off, a conversation is lost only when a request needs its room.
- With it on, behaviour is unchanged by PRs 1 and 2.
- The host tests and card runs above pass, or the owner has decided the 90 % decode row.
- No share of the pool, model name or new option is added.
- `kv_dropped_tokens` still names every loss and its reason.

## Notes

### What the owner must decide

1. RAM cache on for qwen4-tp2-xtx-iq8r. It is a main layout, so it changes only on the owner's order, with the numbers from step 1. Recommended if decode is level: a cleared conversation then comes back from RAM.
2. Only if decode at 90 % of the pool turns out slower: keep the conversations, or keep the quarter free for experts, on layouts without a RAM cache. Recommended: turn the RAM cache on there, which gives both, because part A then keeps clearing ahead without loss.

The layouts with the RAM cache on need no decision unless the check shows a change.

Design only. No code has been written and no prediction has been tested. Related: RSC44 (cache design, snapshot order), RSC53 (largest cache without a speed cost), RSC58 (the runs), RSC59 (RAM cache size as a default).

### What the owner must decide

Nothing for PR 1.

1. RAM cache on for qwen4-tp2-xtx-iq8r. It is a main layout, so it changes only on the owner's order, with the numbers from RSC59 trial 1. Recommended if decode is level: a cleared conversation then comes back from RAM.
2. Only if decode at 90 % of the pool turns out slower: keep the conversations, or keep the quarter free for experts, on layouts without a RAM cache. Recommended: turn the RAM cache on there, which gives both.

Related: RSC30 (where the slow scan came in), RSC44 (cache design, snapshot order), RSC53 (largest cache without a speed cost), RSC58 (the runs), RSC59 (RAM cache size as a default), RUM76 (memory lent to experts at admission).

2026-12-25. PR 1 is merged (#3766). One remaining step: PR 2 with its card runs, bigcherry-2 after RSC57. PR 3 is dropped.

**PR 2, card result on qwen4-r9700-iq4r, RAM cache off (26 December, bigcherry-2; cause read from the logs by bigcherry-3).** The measured case holds: 944,128 of 947,721 tokens found again, first token 0.89 s instead of 54.2 s. Decode at 1 and 8 clients is within the old build's spread. Eight 54K prompts on a full pool fail the plan's rule: last first token 71.3 and 71.0 s against 68.5 and 67.7 s, longest gap in the running reply 0.327 s against 0.306 and 0.304 s.

**Likely cause: the card holds conversations where it held experts.** The old rule leaves a quarter of the pool free, and up to 1,312 experts (1.94 GiB) are lent that room. The new rule keeps the pool full, so more experts are copied for the prompt steps.

| Whole run | Old, two starts | New, two starts |
|---|---:|---:|
| Experts copied for prompts | 761.4 / 760.1 GiB | 783.3 / 781.0 GiB |
| Experts read in place, no room in the ring | 707 / 1,537 | 17,524 / 19,390 |
| Units moved by a take-back | 52 / 57 | 104 / 104 |

20 to 23 GiB more over a link of about 7 GB/s (an estimate) is about 3.3 s, the size of the loss (2.5 to 3.6 s in the wave, 0.7 s in the last filling prompt). The 50 more units moved by take-backs are about 0.1 GiB: they are not the cause, and RUM77's size of the take-back would not change it.

**So it is a trade, not a fault in the code:** about 0.4 s for each new 54K prompt on a full pool, against 53 s when a long conversation returns.

**The RAM cache should avoid it.** With it on, clearing ahead keeps a copy and the experts keep their room; PR 2 changes nothing there. All five production layouts have it on. It is off only in the test layouts qwen4-r9700-iq4r and flashnext-r9700, because of the slowdown RSC61 repairs. So PR 2 changes no production layout today.

**Decision: PR 2 stays a draft until RSC61's run E.**

- Run E gets the measured case once with the RAM cache on (qwen4-r9700-iq4r): the 947,721-token conversation, the 54K request, the return. Pass: at least 940,000 tokens found again from card and RAM together, first token under 5 s. This was never measured.
- qwen4-tp2-xtx-iq8r: only the pair with `host-kv-mib: auto`, which is what ships. The arms with the RAM cache at 0 are dropped.
- If run E passes and the RAM cache goes on in both test layouts, PR 2 is closed unmerged; whoever states a RAM cache of 0 keeps today's rule. Otherwise the fallback is a narrower rule: without a RAM cache, clear ahead only conversations that nobody has come back to yet. Then the wave behaves as today, and a conversation of several turns stays. It needs its own run of both cases.

**Parked, 27 December (branch limit).** #3792 is closed without merging; its last commit is `6f912e7ee` (GitHub keeps it: `git fetch origin refs/pull/3792/head`). It changes no production layout, because all five have the RAM cache on, and the decision above holds it until the run with the RAM cache on. Reopen it only if that run fails.

2026-12-27, closed. The freeze is repaired (#3766). The second change (#3792) stays unmerged: it helps only without a RAM cache, and all five production layouts have one. With the RAM cache off, a conversation can therefore still be cleared before a request needs its room; that line of the acceptance is not met, by decision. Not measured: the return of the 947,721-token conversation with the RAM cache on. If it is found slow, take up the commit named above.

## Change Log

- 2026-12-24T23:17:34.583105+00:00 (created-by): Created by agent
- 2026-12-24T23:18:22.292694+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-24T23:42:27.668270+00:00 (updated-by): Updated: section:title, priority='P0', section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-25T09:59:50.108036+00:00 (updated-by): Updated: section:validation
- 2026-12-25T10:19:11.756286+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:34.887186+00:00 (state-transition): State: pending → in_progress
- 2026-12-25T17:58:12.306880+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:51.989261+00:00 (state-transition): State: in_progress → completed
