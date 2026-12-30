---
id: RSC67
order: 20
plan: run-serving-configuration
state: in_progress
created-at: '2026-12-28T10:33:31.579051+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
work: M
priority: P1
---

# Record KV cache traffic and replay it through any cache method

## Description

Which cache rule is best can only be answered from real traffic (owner approved recording on 1 December: no prompt text or token ids, no production performance cost). Build an off-by-default recorder of request chains, lengths and times, and a card-free replay that runs any cache method over a trace.

**30 December 2026, owner (through bigcherry-1): record real traffic only when a question needs it, not now.** Step 4 is not started and not asked for again before such a question comes up. The recorder stays an experiment outside the releases until then.

## Steps

1. [x] Recorder and its options `kv-trace` and `kv-trace-max-mib` ([#4005](https://github.com/audiagentic/bigcherry/pull/4005), rad0147). Off by default. The 27B pair below exercised this on cards.
2. [x] Replay, without cards. The command uses the shared carousel cache rig. The recorder headers and exact fixtures are part of the native host suite.
   - a. Two more facts in the trace's first lines: the snapshot retention rule and the copies planned per step.
   - b. Move the class `Carousel` out of `carousel.cpp` into a header that both programs use. The carousel's printed results must stay the same, byte for byte.
   - c. `bc_kv_cache_replay TRACE [options]`: reader, block table, scheduling, snapshots, output.
   - d. The exact proof described below, as a test in CI.
3. [x] One card pair on the 27B with the request sequence of RSC44's run Q27C: recording off, then on. It gives the cost of recording and the first real trace. Then replay that trace with the method it was recorded with.
4. [ ] Recording in production, with the owner's word. Two days of traffic, then the questions in the table below.

## Detailed Solution & Technical Design

### What the replay has to answer

| Question | Compared |
|---|---|
| Is overlap the right default for real traffic, and at which size? (RSC44) | copy-all, `overlap` auto, responsive, 25 % and 50 % of the cache |
| Are there enough snapshots? | the recorded count, half, double, no limit |
| Is 1.5 times the card cache the right RAM size? | 0.5, 1, 1.5, 2, 3 times |
| Does the conversation order (rad0133, not registered) save more than plain age? | the order on and off |

The result of each is one table: tokens reused, tokens computed again, returns that found their whole history, requests that waited for copies, tokens copied each way.

### The trace (as built)

Numbers only; the format is described in `trace_record.h`. `P N` means: the chain continues block P, then N new blocks follow, numbered on from the last new one anywhere in the file.

Version 1 headers now include the checkpoint retention policy (`checkpoint_policy`), the maximum copy count (`copy_limit`) and the ordinary budget beside a step (`copy_beside`). The recorder gets the final values after the engine configures the expert prefetch. A reader ignores unfamiliar header keys. The replay uses the ordinary step budget beside mixed and decode steps, the existing prefill limiter on prompt-only steps, and the maximum for flushes. Older traces use the maximum beside each step, with a configurable fallback when neither limit was recorded.

### Reading it back

- **Blocks to tokens.** Keep one array `parent[block]`. The first new block's parent is P, each further one's is the block before it. The chain of a request is the walk from its last block to 0, reversed. Give block n the tokens `(n, 0, 0, ...)`: equal blocks get equal hashes and different ones do not. Tokens past the last whole block get a value unique to the request.
- **Prefill order.** Use the engine’s governor key and the replayed prompt remainder. The engine records the effective governor for future traces. Use `--prefill-governor SPEC` for an older trace. Preserve recorded admissions and evaluate the predicted first-token step against the recorded `T` event.
- **Sizes.** Build the pool from `block_tokens`, `vram_entries` and the host size in entries (`host_mib` divided by `entry_bytes`). Stop if the pool the engine code builds differs from the recorded one by more than 1 %.
- **Refuse** a file with an unknown version. A file with `D` lines (lost events) is replayed, but is no proof. A `Z` line ends it. Requests still open at the end are released there.

### Playing it

The recorded steps set the order; the replay does not predict speed.

| Event | Replay |
|---|---|
| `A` | remember the prompt's chain |
| `L` | look up, restore, adopt, as `Carousel::run` does. A second `L` of the same request means it was preempted: free it first |
| between `L` and `T` | the prompt grows by at most `step_tokens` a step; publish on the way when `early_publish=1`, otherwise at `T` |
| `S`, on models with a running state | reserve the snapshot at that position, commit it one step later |
| `T` to `F` | the reply grows evenly up to the total in `F` |
| `F` | publish, note the session, free the blocks |
| the step counter moves on by k | k rounds of tier work, the same function the carousel calls |

Two cases need care:

- **The replayed method reuses less than the recorded one.** Then it computes a part again for which the trace has no `S` lines. Take the recorded positions plus every multiple of `interval` in that part.
- **Models with a running state** (`state=linear` or `window`) resume only at a snapshot. Use the engine's own store and lookup, never a copy of the rule.

Several requests run at once and share the pool, so `L` can find it full. Make room as the scheduler does; if nothing more can go, count the request as `delayed` and try again at the next step.

**Not modelled, to be said in the output:** memory lent to experts, copies while no step runs, saving at a stop, and that a slower or faster prompt would change later arrivals.

### Exact proof without a card

Run the carousel's schedule through the real `Recorder` (arrival, admission, first token, release), then replay the file with the same method and sizes. Reused tokens, copies and waits must equal the carousel's own figures exactly, for copy-all and overlap, with one request at a time. A second test runs four at once and checks the invariants after every request. A third covers a preempted request, a shared system prompt and a file cut off by the size limit.

## Code Samples & Guidance

```cpp
struct Trace { Header h; std::vector<uint64_t> parent{0}; std::vector<Event> events; };

uint64_t extend(Trace& t, uint64_t p, int64_t n) {          // "P N": returns the chain's last block
    for (int64_t i = 0; i < n; ++i) { t.parent.push_back(p); p = t.parent.size() - 1; }
    return p;
}

for (const Event& e : t.events) {
    for (; step < e.step; ++step) { grow(running); commit_snapshots(); rig.tier_work(); }
    apply(e);                                                // the table above
}
```

`extend` relies on the writer numbering blocks in the order of the file. Check that P is not larger than the number of blocks read so far.

## Files

- Done: `engines/radiance/components/kv-cache/trace_record.{h,cpp}`, `engine/trace_hooks.cpp`, rad0147.
- Step 2: `tests/cache_rig.h` (from `carousel.cpp`), `tests/replay.cpp`, `tests/trace_replay_test.cpp`, `trace_hooks.cpp` and rad0147 (retention and copy budgets), `CMakeLists.txt`, the host CI runner and the component's README.

## Validation

- Step 2: the exact proof above in CI; the carousel's output unchanged; the recorded behaviour traces (`tests/golden`) unchanged; a trace of 100,000 requests replays in under a minute on one core.
- Step 3: one pair, off and on. First-token time of a 200K-token prompt and decode time inside the spread of the two starts; no `D` line. The replay's reused tokens, summed over all admissions, within 5 % of the recorded `resume_tokens`; list the ten requests that differ most and explain the largest.
- If the 5 % is missed, fix the replay before it decides anything.

## Effort & Risk

Step 2 is medium-sized and free of cards. The main risk is a replay that looks right and is not: the exact proof and the 5 % check stand against that. Step 3 needs about 20 minutes of the three cards the 27B uses.

## Standards



## Acceptance Criteria

Off by default with no file and no thread; a trace holds numbers only; no measurable cost; the replay reproduces recorded reuse within 5 %.

## Notes

30 December 2026: steps 2 and 3 detailed for the implementer. The recorder has been on main since #4005; no trace of real traffic exists yet, because recording stays off until the owner agrees.

Step 2's Recorder fixtures reproduce copy-all and overlap counters, including the smaller beside-step budget. Both carousel workloads preserve all deterministic output, and 100,000 requests replayed on one CPU in 3.254 seconds. The host suite is a merge gate. See [the card-free evidence](../../../evidence/2026-12-30-rsc67-cache-replay/README.md) and `artifacts/RSC67`.

Step 3 on 30 December matched 455,616 recorded resume tokens across all 73 requests, with zero unfinished and no request-level reuse differences. The recording pair kept 24.67 ms decode steps and measured 119.110 s off versus 119.587 s on for the 210,862-token cold prompt. The offline follow-up uses the 27B governor’s running-work order (RV9903). See [the card and replay evidence](../../../evidence/2026-12-30-rsc67-cache-replay/README.md#first-on-card-trace).

## Change Log

- 2026-12-28T10:33:31.579051+00:00 (created-by): Created by bigcherry-2
- 2026-12-28T10:33:39.913505+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-28T23:40:35.823571+00:00 (updated-by): Updated: order=4
- 2026-12-29T10:24:21.275982+00:00 (updated-by): Updated: order=8
- 2026-12-29T23:35:36.644806+00:00 (state-transition): State: pending → in_progress
- 2026-12-30T00:02:48.910987+00:00 (updated-by): Updated: section:detailed_solution, section:files
- 2026-12-30T00:17:15.556590+00:00 (updated-by): Updated: section:steps, section:notes

## Reviews

- RV9903
- 2026-12-30T01:20:19.978148+00:00 (updated-by): Updated: section:steps, section:detailed_solution
- 2026-12-30T01:20:49.411837+00:00 (updated-by): Updated: section:notes
