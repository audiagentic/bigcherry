---
id: RUM31
order: 8
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-05T23:30:44.964996+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Helper faults: a wrong or missing expert is caught, and a dead helper is named

## Description

**Later.** Set aside on 15 December 2026. Resume when a wrong output is traced to a helper, or when the helper path is next changed. Open, but nobody works on it now.

Since 28 December 2026 this item also holds, at the end of the notes: a helper that dies while expert loans are live.

WHAT: before the engine uses helper results, check that each helper returned exactly the experts it was asked for, with the right weights. The expected set per helper is derived from the router output before local masking or fused injection, independently of what is published to the helper.

WHY: serving has no such check. The transport checks that a result matches the request's declared route count, which does not prove that count or its contents are what the router chose; an omitted expert would give a silently wrong answer. Not known to have happened.

WHEN: after helpers run on the engine's own blocks and executor (RUM26), so the check is built once on the final path. Bring it forward if wrong output is traced to a helper or the hand-off.

HISTORY: a host library and model were built 2026-12-03/04 and wired into serving; the wiring swept every route on every layer and step with no consumer, its budget was never supplied and every remote-helper start was refused, so it was removed (58ac80a75). The library, model and tests are parked in tools/lab/radiance/route-completeness. Design: docs/design/f3-native-route-completeness.md.

## Steps

- [x] Re-read the design against the helper path; decide whether a route check is needed (no; publish kernel checked on the cards)
- [x] Name the helper: helper_fault records the first cause; engine failure path, bc-serve owner record and front message
- [x] Omission cases on the real publish kernel, including empty, all-helper and split routes
- [x] Delete the lab directory

## Detailed Solution & Technical Design

Design of 28 December 2026 (bigcherry-4), for review before code. It replaces the parked route-completeness design.

### What main already does

- **Dead helper.** `HelperWatch` holds a pidfd per helper, logs helper number and pid, and calls `raise_fault`. GPU waits trap on `helper_fault` or on a request status that is not zero; CPU waits return. No hang. A helper that stops itself raises the same flag.
- **What the request says.** Every path ends in `Engine::fail_loop`, which fails all requests with `the engine stopped on an error and is not serving (<status>)`. The status is whatever the first secondary failure was. The recorded kill run (rad20-helper-kill-10271238) shows `out of memory` (idle), `device error` (decode, prefill) and `shape this kernel does not serve`. None names the helper. This is the gap.
- **Wrong or missing expert.** The publish kernel masks a route locally and writes it into the owning helper's request in one pass, by one predicate (`route_role`, `r3_moe_owner_has`), and `route_count` is that pass's own counter. A helper refuses (status -EINVAL, the engine traps) a route that is out of range, not held or given twice. Route-mark traps on a weight that differs from the router's bit for bit, on a second route for a slot, and on a request of another ticket. `tp_exactly_once_test` runs the same predicate on the host and fails a mutant that loses a row. Results are positional: a helper returns no route list of its own.

### Decision on completeness

No runtime check. The parked design compares route records that the engine itself wrote with a second derivation by the engine; it says nothing about the helper's arithmetic, and no wrong or missing expert has ever been seen. Delete `tools/lab/radiance/route-completeness/` and mark `docs/design/f3-native-route-completeness.md` as dropped, with this reason. Not covered: an error in the publish kernel outside the shared predicate; a card exactly-once test would be the cheap answer if one is suspected.

### Correction after the card run, 29 December

"Every path ends in `Engine::fail_loop`" is wrong for a helper lost during a step: the trapped wait stops the queue and
`aql.cpp` `on_queue_error` calls `fatal()` (exit 70). The named reason below covers idle and host-side failures. For a
kill during a step the owner records the cause (`child_gone`) and the front appends it to the client's error; a client of
plain `bc-serve serve` sees a closed connection while the log names the helper.

### Named reason

1. `helper_fault` itself records who raised it first: 0 none, 1 the engine, 2 + i helper i, set by compare-and-swap. Every
   reader still tests zero or not zero, and the header keeps its layout.
2. The plugin ABI has `bc_moe_remote_fault_reason(gen, buf, len)`: the failed helper, else a helper with a refused request
   slot, else nothing.
3. `fail_loop` asks `BcMoeRemoteAdmission::stop_reason`, which gives the scheduler that text and a device error.
4. For a kill or refusal during a step the `bc-serve` owner picks the cause (a helper ended by a signal, the one
   `helper_fault` names, one with a non-zero exit, a refused request slot, the engine), records it as `child_gone`, and
   the front appends it to the client's error.

Other requests are not spared: a helper's experts cannot be computed elsewhere at run time, so the engine stops as today, and every queued or running request fails with the same named reason. No failover.

### Not in this change

"Serving goes on after the recall of a loan fails with a device error": the engine treats a device fault as not recoverable in-process, and there is no fault injection on a real card. Kept as a note with the resume trigger; no work.

## Code Samples & Guidance

```cpp
// moe_remote_shm.h
inline void raise_fault(Header* h, uint32_t cause = kFaultEngine) {   // first cause wins
    uint32_t none = 0;
    __atomic_compare_exchange_n(&h->helper_fault, &none, cause, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    notify(h);
}
```

## Files



## Validation

29 December 2026 (AEDT), Flash-Next on four cards, production layout.

- **Publish completeness** (`mailbox-publish-bench --complete 1`): 192 cases each on gfx1201 and gfx1100 with 2 and 3 helpers, 0 incomplete, both broken cases caught.
- **Helper killed while idle:** engine log `remote MoE helper 0 (pid ...) failed`.
- **Helper 1 killed during decode and during prefill**, through `bc-serve front`: 10/10 checks; the client's error is `managed connection closed: helper 1 was killed (signal 9)`, with no PID or log path; no helper or GPU process left.
- Host suites 7251 passed, 118 skipped, 0 failed; lane build and component tests pass.

Not shown: serving after a loan recall that fails with a device error (no fault injection on a real card; the engine treats a device fault as not recoverable).

## Effort & Risk



## Standards



## Acceptance Criteria

- A recorded decision, with the card check that supports it, that the publish path cannot omit a result; the lab directory deleted.
- A helper's death or refusal ends the request with a reason that names the helper.
- A remote-helper start works with the production configuration.
- No code on a successful step changes.

## Notes

Related: RUM26. The route cells of the Qwen4 lab probe (routes.cpp) were removed: they included a header already gone from the tree.

2026-12-15 review. Unchanged in intent, waits on RUM26's final path; no slice before then. Parked, not dropped: not known to have gone wrong in serving, so there is no measurable gain to name. If wrong output is ever traced to a helper, this comes forward.

## Taken over on 28 December 2026: a helper that dies while expert loans are live (RSC43)

Both parts must end the request with a reason that names the helper, through the same path into the engine.

- **Left:** the helper's fault is the reason of the request and is logged with helper number and process id, not as out of memory, a device error or an unsupported shape. Tested before a request is admitted, while it runs and at the stop, with every case of `rad20-helper-kill.sh` or its successor. Other requests are unharmed. On a real engine, serving goes on after the recall of a loan fails with a device error; RSC20 showed this only for the scheduler with a stand-in cache.
- **Gates:** the reason arrives through a supported plugin seam; no slowdown in pairs on the same day.
- **Resume:** a helper dies while loans are live and the message is wrong or another request suffers, or the loans are changed next.

## Change Log

- 2026-12-05T23:30:44.964996+00:00 (created-by): Created by agent
- 2026-12-05T23:31:01.479744+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-12-15T12:46:31.240098+00:00 (updated-by): Updated: section:notes
- 2026-12-18T08:41:47.640962+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:13.799838+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:58:32.981029+00:00 (updated-by): Updated: section:title, section:notes
- 2026-12-28T11:53:47.895862+00:00 (updated-by): Updated: order=8, priority='P1'
- 2026-12-28T12:19:11.602242+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-28T12:19:11.683287+00:00 (state-transition): State: pending → in_progress
- 2026-12-28T14:12:04.715793+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-12-28T14:12:04.833512+00:00 (state-transition): State: in_progress → completed
