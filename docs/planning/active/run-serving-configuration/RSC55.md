---
id: RSC55
order: 6
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T10:46:07.789075+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
priority: P1
work: M
---

# Every start shows the settings in effect, where each came from, and what is slower than it should be

## Description

Owner, 2026-12-24: "Do we not have defaults? It should not crash because of little things like that - we should output the configured runtime settings that the engine starts up with or determines so we know what it is running."

Two things follow:

1. Every start prints one short summary of what is really running, with the source of each value. The same data is in a file and in `bc-serve status`.
2. A setting that does not fit is lowered to what fits, with a warning. It does not stop the start.

**The case that showed the need.** On 2026-12-24 NemoChonk started with a cache of 1,991,792 tokens, chosen by the launcher. The R9700 then held 121 of its 5,336 experts. A cold 32K prompt took 44.7 s where 9.3 s is normal ([NCK27](../run-nemochonk-tp3/NCK27.md)). The start printed only the cache size and looked healthy.

**Most of the data exists, but nobody sees it.**

| Where | What it has | What is missing |
|---|---|---|
| Engine log, `STARTUP REPORT` | Every option not at its default with its source, derived values, findings | About 200 lines among others in a log file. bc-serve does not show it |
| Engine, `GET /diagnostics` | The same as JSON, with every option | Experts and cache for each card. Nothing reads it at a start |
| Engine finding `experts-from-host` | It did report 16.23 GiB of experts in RAM in the case above | It is a note, not a warning, and says the same where RAM is normal |
| bc-serve, `kv capacity` lines | Cache size for each card | The only lines about the running engine that bc-serve prints |
| `feature-states.v1.json` | Seven features | Written from the config before the engine starts, so it says what was asked for, not what acts |
| `feature-report --run` | Whether a feature acted | Run by hand after the run |

So this item collects and compares. It does not add a second place that decides settings: the engine stays the authority for its own values, and bc-serve for the values it works out.

## Steps

Steps 1 to 4 are on main. Left: step 5c. bigcherry-4 builds, bigcherry-3 reviews the code, codex-rum64-212 the design. Each letter is one PR.

1. [x] Summary from what the engine already reports (#3716).
2. [x] Experts and cache for each card, and the avoidable-spill warning (#3737).
3. [x] What helpers, prequeue, drafter and RAM cache really do (#3723, #3728).
4. [x] Change since the last good start (#3724, #3736).
5. [ ] **Lower and warn in place of stopping.**
   - [x] 5a. Less free RAM: start again once. Strict mode stops on every warning. Time limits. bc-serve only; needs no cards. S. An engine exit 4 while measuring is handled as before: the plan step lowers the host pool.
   - [x] 5b. Cache tokens and session length: use what fits. `context_limit.h` and rad0130. S. Card starts on the R9700, 28 December.
   - [ ] 5c. One session that does not fit beside the experts' floor. `measurement_pool` (`serving/v2/admission.cpp`) sets aside what is left after a minimal floor in place of the whole session; sessions that fit give the same result (s5_refusal_test, with the numbers of the refused start). `_LIMIT` also lowers a stated length to the pool when `kv-cache-tokens` is not stated. Two starts on the R9700. If RAM has no room for the larger host pool the refusal stays and names the pool. S.
6. Dropped, 27 December: the report of experts that cannot fit with a full cache. The spill warning of step 2 covers what a user can act on.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

In 5a distinguish engine exit 4 in both measuring and live paths (session.cpp) from ordinary process failure. Use one recovery budget across the entire start. Recompute room from current limits, retire the old children before retry, preserve explicit off, and never save a reduced plan under an incompatible identity. Strict mode returns the first warning without retry. A second room failure or unrelated error stops. Show requested and effective sizes, reason and retry outcome in effective.v1.json and status. Test stored and fresh launches, reduced nonzero cache, disabled tier, two failures, unrelated failure, strict mode and the phase time floors with fake children.

In 5b context_limit.h already takes the smaller positive pool and request in limit(). Update both refusal paths (refuse_stated_length and refuse_pool) and their rad0130 callers so a runnable reduction reaches that calculation. Report both limits and retain invalid-input errors. Zero pool tokens means no paged bound here. Test exact fit, one token short, simultaneous reductions, omitted limit and unpaged cache. Update serving-fields.md through the source schema if help changes, the start/status reference and the operator warning examples. Use the existing spill warning from #3737.

## Detailed Solution & Technical Design

Steps 1 to 4 are built; their design is in this file at commit 8b23ba166.

### Step 5: lower and warn

A start stops only when it could not serve what the config asks for, or would not be safe. The code already lowers most sizes: the RAM cache, snapshots down to their floor, the host pool down to its minimum, helper budgets once. A stored plan that no longer fits is sealed or measured again. These refusals are left for a user with a valid config:

| # | What stops the start today | Where | New |
|---|---|---|---|
| 1 | Free RAM shrank between the plan and the start | `recheck_native_host_room`, before and after the helpers; engine exit 4 (its own memory check, rad0011) | Start again once with sizes for the RAM that is free now |
| 2 | `kv-cache-tokens` is more than the cards can hold | `refuse_pool` in `context_limit.h`, called by rad0130 | Use what fits, warn with both numbers |
| 3 | `max-model-len` above `kv-cache-tokens` | `refuse_stated_length`, the same place | One session gets the whole cache, warn |
| 4 | The snapshots cannot be pinned | `engine_kv.cpp`, `refuse(...)` | bc-serve has already lowered the number. If the engine still refuses, exit with 4, so that row 1 applies |
| 5 | `detached-start-s` or `stop-wait-s` below the sum of its phases | `begin_phase` in `session.cpp` | Use the sum, warn |

Row 1 comes first. It can happen on a healthy machine: another program takes memory while the model loads.

**These still stop**, naming the line to change: unknown option, wrong or damaged model file, a cache format or rope setting the model cannot do, no GPU kernel for an operation, missing cards, a card or port in use, an unreadable key file, `--p2p on` without peer access, tables stated as `ram` or `vram` that do not fit, and a card that cannot hold the fixed weights and the smallest cache. A failed first request also stops.

**Row 1 in detail.** `serve_measuring_again` already runs a start a second time in the same process: children gone, power restored, lock and socket kept. Today it acts only when the engine refuses a stored plan. Extend the condition to a room refusal.

What the second start does depends on what it finds:

| Stored plan | RAM cache for the memory free now | Second start |
|---|---|---|
| Usable (`load_carried_measurement` succeeds) | smaller, above 0 | seals the measurement again, no measuring round |
| Usable | 0 | `host_kv_off`: the plan reserved a staging area for the RAM cache, so it measures once without it |
| Missing or not usable | any | measures |

- The stored entry stays. Less free memory does not make a measurement wrong.
- Once only. If the second start is refused too, it stops with the numbers.
- Not for calibration, quality or lab runs, which need the stated sizes.
- The state is `restarting`, so callers keep waiting, as today.
- The reason for the restart is a warning of the start that ends up running. The second `Session` starts with an empty report, so the first hands the warning over with the lock and socket (`HeldControl`). It is then in the printed table, in `effective.v1.json` and in `status`.

**Rows 2 and 3 in detail.** The engine lowers its own value before the plan is final, so the measuring start and the real start do the same. Round down to whole cache blocks. The lowered length takes the path of a derived length (`context_tokens` in the rank record). If a card has less room at the real start, the number may fall again. The plan check then refuses the stored plan and the existing restart measures again.

Three zeros keep their meaning. `kv-cache-tokens` 0 means not stated. A pool of 0 tokens means that no paged group limits the cache, as in a model without one. `kv_planned_tokens_` 0 means that there is no common count to keep. None of them is a size, so none may be lowered, raised or compared as one. All ranks must end with the same token count: after lowering, `cap_pools` runs again over every rank.

**Warnings.** Each lowered value adds one line to `warnings` in `effective.v1.json`: name, asked for, used, reason. It is printed after the table.

**Strict mode.** `--strict-production-features` checks only the feature list, before the start. It must also stop on any entry in `warnings` after `report_effective`. Speed tests and the release check use it, so that a lowered value cannot pass unseen. The warning about a restart counts too. A lowered value is never written back to the config.

### Step 6: expert capacity with a full cache

A startup placement is a snapshot. For each MoE rank show the projected shortage when no KV pages remain available to lend. Work memory can still be lent. Use the mover's actual slot classes, usable bytes, stage reservations and shadow and swap allowances at the planned decode and prompt widths. Derive the small width from the largest configured decode batch including verification. For prompts use the resolved full chunk. Show both widths. Keep existing startup counts unchanged.

For each class count local movable routed units, excluding helper-owned, deliberately hosted and fixed resident units. Compare with eligible fixed slab slots plus usable activation loan slots at that width, excluding all KV loans. Subtract unavailable slots once, only where the plan actually holds them. Clamp each class deficit at zero before summing. For reserves that change with use show a range. Missing rank or loan facts give unknown with a reason. Dense ranks show not applicable. Distinguish expert shards from whole experts. Use the engine's own allocation calculation in the diagnostics patch and consume its values in the serving summary and effective report.

Example output for one card with variable reserves:

    Card 0 at full KV • experts without slots • decode ≤256 rows 527–687 of 5120 • prompt 2048 rows 1275 of 5120

Zero on all ranks at a width rules out adding a helper to cover overflow at that width. A positive count justifies measuring staging bytes and exposed copy time against handoff cost. It does not turn on a helper or issue a spill warning. No startup profiling, extra allocation, admission change or automatic placement change.

## Code Samples & Guidance

**Step 5a**

```cpp
// session.cpp: why this start may run once more
enum class Again { none, stored_plan_refused, room_changed };

// recheck_native_host_room: for admission_refused only, throw RoomChanged (a PlanFailed) and set room_changed_.
// Bad or missing facts stay PlanFailed. child_gone_in_health_gate: the same type when engine_refused_room_.
// In serve(), where `again` is worked out:
const Again why = !refused_stored_plan_.empty() ? Again::stored_plan_refused
                : room_changed_ && !s_.lab_run && !s_.quality && !calibrating ? Again::room_changed
                : Again::none;
bool again = why != Again::none && s_.may_measure_again && exited && failures.size() == 1 &&
             !save_failed_ && !stop_requested();
if (again && why == Again::room_changed)
    held->warnings.push_back("host-room: free RAM changed while starting (needed A, free B); started again with sizes that fit");
// HeldControl gets `std::vector<std::string> warnings`. report_effective of the second session copies them into
// doc["warnings"] before it prints, writes and applies strict mode.

// begin_phase
if (stated.count() && stated < least) { warn(key, stated, least); stated = least; }

// report_effective, when doc is complete and before `running` is written
if (strict && !doc.at("warnings").empty()) throw PlanFailed("strict: " + first(doc.at("warnings")));
```

**Step 5b**

```cpp
// context_limit.h: in place of refuse_pool and refuse_stated_length
struct Fitted { int64_t tokens; std::string why; bool refuse = false; };   // why empty: nothing changed

inline Fitted fit_pool(int64_t pool, int64_t stated, int64_t block) {
    if (stated <= 0) return {stated, ""};              // not stated
    if (pool <= 0) return {stated, ""};                // no paged group bounds it, as refuse_pool does today
    if (pool >= stated) return {stated, ""};
    const int64_t used = pool / block * block;
    if (used == 0) return {stated, "kv-cache-tokens " + str(stated) + " does not fit: the cards hold less than one block", true};
    return {used, "kv-cache-tokens " + str(stated) + " does not fit; " + str(used) + " used"};
}
inline Fitted fit_length(int64_t length, int64_t cache) {
    if (length <= 0 || cache <= 0 || length <= cache) return {length, ""};
    return {cache, "max-model-len " + str(length) + " is more than the cache; " + str(cache) + " used"};
}
// block: the largest block size of the paged groups over all ranks, so that every group holds whole blocks

// rad0130, _LIMIT:
cap_pools(bc_kv_probes, rank_cfg_, cfg_.kv_cache_tokens);                     // as today
const int64_t pool = pool_tokens(bc_kv_probes, rank_cfg_, kUnboundedTokens);  // the least rank
const Fitted cache = fit_pool(pool, cfg_.kv_cache_tokens, block);
if (cache.refuse) { RAD_ERR(...); return RAD_E_NOMEM; }
if (!cache.why.empty()) {
    cfg_.kv_cache_tokens = cache.tokens;
    for (Config& c : rank_cfg_) c.kv_cache_tokens = cache.tokens;
    cap_pools(bc_kv_probes, rank_cfg_, cache.tokens);      // again: the ranks with more room come down to the same count
}
if (cfg_.kv_cache_tokens > 0 && kv_planned_tokens_ > 0)    // 0: no common count to hold; never raise it
    kv_planned_tokens_ = std::min(kv_planned_tokens_, cfg_.kv_cache_tokens);
// then: fit_length for a stated max_ctx (cfg_ and every rank_cfg_); a derived one goes through limit() as today;
// then: RAD_WARN(why) and a finding of level warn, which bc-serve copies into `warnings`;
// last: m.stated / m.requested_kv, so the report prices what is used.
// rad0130, _DERIVE: the early check for a stated length calls fit_length too.
```

Check one thing first: main takes `min(kv_planned_tokens_, kv_cache_tokens)` without looking for 0. If 0 can occur there, the line above keeps it at 0, which is what main's `min` gives.

## Files

- 5a: `engines/radiance/components/serving/session.{h,cpp}`, `effective.h`, `session_test.cpp`
- 5b: `engines/radiance/components/serving/context_limit.h` and its test, `engines/radiance/patches/rad0130_context_defaults/patch.py`, the options table in the layouts README (it says a cache that does not fit is refused)
- 6: the diagnostics patch (rad0074 or rad0130), `effective.h`
- `engines/radiance/components/serving/README.md`: which refusals are left

## Validation

**Step 5a, without cards** (fake engine of `session_test.cpp`). Count the measuring rounds:

| Case | Expected |
|---|---|
| Room refused before the helpers, after the helpers, and by the engine (exit 4); usable stored plan; the RAM cache shrinks but stays above 0 | one restart, 0 rounds, the entry kept |
| The same, but the RAM cache shrinks to 0 | one restart, 1 round without the staging area, the entry kept |
| The same with a stored plan that cannot be carried | one restart that measures |
| The same without a stored plan | one restart that measures |
| The second start is refused too | stops with needed and free bytes |
| After a restart that worked | the warning is in the printed table, in `effective.v1.json` and in `status` of the second start |
| The same with strict mode | stops before `running` |
| Stop requested in the first start | no restart |
| Lab, quality or calibration run | no restart |
| Exit 2 (plan mismatch), a crash, a port in use | as today |
| Time limit below the sum | the sum is used, one warning |
| Strict mode with a lowered value, or with an avoidable spill | stops before `running` |

**Step 5b, without cards.**

Functions alone: not stated (0), pool 0, equal, one block too large, far too large, less than one block; length 0, above, equal to and below the cache.

Through the real planner (`KVManager` probes, as `context_limit_test.cpp` builds them), not only the functions:

| Case | Expected |
|---|---|
| Stated cache too large, equal ranks | every rank holds the same lowered count |
| The same, uneven ranks (164/164/184) | the least rank decides; `cap_pools` brings the others down; the freed memory goes to experts |
| Groups with different block sizes | whole blocks in every group |
| Cache not stated | plan equal to main's |
| No paged group | plan equal to main's, no warning |
| `kv_planned_tokens_` 0, smaller and larger than the lowered count | 0 stays, the smaller stays, the larger comes down |
| Stated length above the lowered cache, and a derived length | both end at the cache |
| Measuring start and serving start | the same tokens |

Every shipped layout gives the same plan as main.

**On cards for step 5:** one start of a two-card layout with `kv-cache-tokens` above what fits, and one request, as part of a run that is needed anyway.

**Step 6.** Verify per-class arithmetic against mover data. With 5120 units, 3877 slots including 32 shadow, 748 usable working slots before a variable 0–160 swap allowance and no KV loan, decode lacks 527–687 slots. With no work loan and no loan reserve, prompt lacks 1275. Test an all-resident rank, unequal classes, protected and helper units, deliberate host placement, sparse attention ranks, missing fields and an older engine. Check the line against the effective report. Validate staging separately from mover statistics, since the prompt stager has its own counters.

## Effort & Risk

Medium. The main risk is too many warnings, so that nobody reads them. Each warning therefore needs a reason to act and a named setting. The second risk is step 5 hiding a real fault: only sizes and optional features are lowered, and strict mode stops for tests and releases.

## Standards



## Acceptance Criteria

- Every `bc-serve` start prints one summary with the source of each value, and `status` and `effective.v1.json` show the same.
- The NemoChonk case of 2026-12-24 gives a clear warning at the start.
- Layouts that work as intended start with no warning from this item.
- A size that does not fit no longer stops a start; the summary shows what was asked for and what is used.
- No secret is written or printed.

## Notes

Related: [NCK27](../run-nemochonk-tp3/NCK27.md) fixes the cause of the NemoChonk case. [RSC49](../../completed/run-serving-configuration/RSC49.md) step 2 (report what really runs) continues here for the start; its report after a run stays there. [RSC53](../../completed/run-serving-configuration/RSC53.md) measures the best cache sizes.

The figures come from the two start logs and measurement receipts of 2026-12-24 on build 1091e756. Nothing was built or run for this design. Line and function names are from 2.12.1 and must be checked after the 2.13.0 port.

2026-12-25: steps 1 to 4 compared with main and closed. Step 5 rewritten from the code of 2130.1.0. Five refusals are left that a user with a valid config can reach, and an existing restart covers the most likely one. The list of refusals planned as the first PR is now the table in the design.

## Change Log

- 2026-12-24T10:46:07.789075+00:00 (created-by): Created by bigcherry-3
- 2026-12-24T10:46:54.066355+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes

## Reviews

- RV9876
- 2026-12-25T10:13:44.123198+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-25T11:20:04.087211+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:files, section:validation
- 2026-12-25T11:20:04.223243+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:22:44.859413+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation
- 2026-12-27T15:09:38.450992+00:00 (updated-by): Updated: section:steps
- 2026-12-27T16:19:19.776316+00:00 (updated-by): Updated: section:steps
