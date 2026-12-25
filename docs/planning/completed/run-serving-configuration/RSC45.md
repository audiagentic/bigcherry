---
id: RSC45
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-23T02:51:18.597486+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P1
---

# A start sizes the pinned host pool from the model and the host, and never refuses a layout that fits

## Description

The shipped flashnext-r9700 does not start. On 2120.6.4, and on the #3545 build, bc-serve exits 97 and the measuring engine's log says BC_CFG_ADMISSION_REFUSED. With the pool set by hand to 49152 MiB the same build starts and answers, on a host with about 176 GiB available.

**Since when.** #3016 (2026-12-16; first in 2.9.0-r64 and 2090.27.6) removed `host-pool-mib: 45056` from this layout as only a first-round seed. Its description says the flashnext-r9700 start was not run. Without the line, the first measurement uses the built-in 9216 MiB of `memory.host_pool_mib`. The date comes from the code and the arithmetic below; no older release was started to confirm it. The int8 cache change (#3235) is not the cause: the cache takes 332 MiB.

**Why.** bc-serve measures with a first pool, derives the right pool from that measurement and measures again. The first pool must therefore be large enough for the measurement to finish. If it is not, the engine exits inside the measurement, no plan is written and the derivation never runs.

| Quantity (measured run, R9700) | Value |
|---|---|
| Experts plus two spare units | 63,674,642,432 bytes |
| Room for experts on the card beside one full session | 27,029,782,528 bytes, 25.17 GiB |
| Expert floor with a 9216 MiB pool | 50.30 GiB: refused |
| Expert floor with the former 45056 MiB pool | 15.30 GiB: fits |
| Least pool that fits | 34,948 MiB |
| Pool bc-serve derives once a measurement finishes | 62,854 MiB |

Two more faults on the same path:
- The derived pool holds every expert no helper owns, including those that stay on the card. A host with room for 34,948 MiB but not 62,854 MiB is refused although the model fits.
- bc-serve's own message gives only a log path. `engine_reason` reads lines that start with `E`, and this refusal starts with `radiance: config:`.

Any layout without helpers whose experts exceed the card by more than its first pool can fail in this way. Of the shipped layouts that set no pool, flashnext-r9700 is the one known to.

## Steps

- [ ] PR 1: a measurement always finishes when a larger pool would let it; the refusal reaches the user.
- [ ] PR 2: the derived pool is limited to what the host has.
- [ ] Start flashnext-r9700 as shipped, from the built bundle.

## Detailed Solution & Technical Design

### Decisions

1. **The measuring engine finds the pool it needs; the launcher does not guess one.** Only the engine knows the static weights, the cache for one session and the card's free memory. A seed computed by the launcher from the model size would also start this layout, but layouts whose experts fit the card (pool 0 today, one measurement) would then measure twice.
2. **Measuring only.** A serving start or a check still refuses a pool that is too small.
3. **No layout gets a pool written back in, and the 9216 default does not change.** It stays a first value whose size no longer decides whether a start works.
4. **The plan reports the pool it was configured with and the floor at that pool.** The launcher checks that the pool in the plan equals the pool in its key (`check_plan_for_configuration`). Such a plan is never served: the launcher derives another pool from it and measures again.

### PR 1: finish the measurement (rad0011, serving)

In `bc_plan_memory_note`, before `refit_serving_pools`:

```
configured_pool  = cfg.host_pool_mib
configured_floor = vb.expert_floor
if mode == measure and placement == "expert_tiered":
    # what the card can give the experts beside one full session
    room = floor_to_mib(vb.claimable - vb.stage - vb.statics - ceil_to_mib(kv_one)) - 1 MiB   # 1 MiB: weights round up apart from the cache
    if room >= 0 and vb.expert_floor > room:
        unit = max(wf.expert_unit_max for wf in wfs)
        add  = ceil_to_mib(vb.expert_floor - room + 2 * unit)       # bytes, checked for overflow
        cfg.host_pool_mib += add / MiB                              # a rank; the planner and the pools below read this
        vb.expert_floor    = max(0, vb.expert_floor - add + 2 * unit)
        RAD_INFO("plan memory: a %d MiB host pool leaves %s of experts for a card with room for %s; measuring with %d MiB", ...)
fitted = refit_serving_pools(... vb.expert_floor ...)               # unchanged
```

- `2 * unit` is needed because `expert_vram_floor` is capped at the whole expert plane while the pool is smaller than two units. With it the new floor is never understated.
- When the plan is recorded: `p.host_pool_mib = configured_pool` and `p.vram.expert_floor = configured_floor`.
- `room < 0` (static weights and one session do not fit) stays a refusal. More host memory does not help there.
- `resolve_table_placement` ran earlier with the smaller pool. The next measurement repeats it with the derived pool, so its answer in this round is not used.

In `write_native_manifest`, where the derived pool is compared: if it equals the plan's pool while `vram.experts < vram.expert_floor`, throw with both numbers. A plan that needed a larger pool must never be sealed.

`engine_reason` (session.cpp): if no `E` line is found, return the first `radiance: config:` line joined with the line after it.

For flashnext-r9700 this gives two measurements: 9216 MiB (planned with 34,953 MiB) and 62,854 MiB. That is the count of the run with 49152 MiB.

### PR 2: limit the derived pool to the host

The derived pool stays the preferred size. It is reduced only when the host cannot hold it.

```
want = derived_host_pool_mib(r, ranks)                       # as today
need = plan.host_pool_mib + ceil_mib(vram.expert_floor - vram.experts + 2 * unit), at least 0      # a rank
room = (min(mem_available, cgroup_headroom) - reserve - margin - ngram - checkpoint_floor - resident_other - helpers) / ranks
room = min(room, (pin_available - checkpoint_floor) / ranks), rounded down to a MiB
if want <= room:  pool = want                                # every manifest of today: same bytes
elif need <= room: pool = room; record host_pool_limit_mib = room; print the line below
else: refuse with want, need, room and each consumer
```

- **The pool comes before the conversation cache.** `room` does not subtract the host KV tier or checkpoints above their floor. The next measurement sizes both from what the pool leaves, as today. The first text subtracted the tier, whose size in that round was set while the pool was still its first value: a large cache would have cut the pool or refused the start (corrected 2026-12-23, review of #3581).
- **The ceiling can only fall.** Keep the first limit unless the new measurement cannot fit the fixed consumers and checkpoint floor with that pool. Before sizing KV, subtract the measured per-rank shortage from the pool, rounding the shortage up to whole MiB. Recheck the expert minimum and record the lower ceiling for replay. Never increase it when more room appears. Refuse with the shortage if the minimum cannot fit or the existing two pool changes have been used.
- **Why recheck.** At 90000 MiB reported available on the R9700, engine startup grew from 433 to 581 MiB between measurements. The first 48378 MiB ceiling then exceeded room by 148 MiB. The 1024 MiB margin covers the interval between writing the manifest and the engine checking host room. It remains reserved in every round. The next pool for these same facts is 48230 MiB.
- **Recorded.** `host_pool_limit_mib` is a new optional field of `resource_inputs`. `derived_host_pool_mib` returns min(want, limit) when it is present, so the writer, `resolve_s8` and the replay of a stored manifest agree from the record alone.
- The live checks (`preflight_host_pool`, `require_measured_host_room`) do not change. A stored plan that no longer fits is measured again, as today.
- Line: `host pool: <pool> MiB of the <want> MiB that would hold every expert; this host has room for no more. Experts beyond the card and the pool: none.`

Stop and report if a pool between need and want does not serve. The planner's floor says it does, but no run has shown it.

## Code Samples & Guidance

| First pool | Host room | Result |
|---|---|---|
| too small (9216) | 176 GiB available | measures, derives 62,854 MiB, measures, serves |
| too small | between need and want | serves with the room there is and says so (PR 2) |
| any | below need | refused, with need, room and each consumer |
| 0, experts fit the card | any | one measurement, pool 0, as today |
| hand-set and too small | enough | same as the first row |
| statics and one session exceed the card | any | refused, as today |

## Files

PR 1: engines/radiance/patches/rad0011_plan_memory/patch.py and its tests and evidence; components/serving/manifest_writer.cpp, session.cpp, session_fake_engine.cpp, session_test.cpp.
PR 2: components/serving/v2/s8_rules.{h,cpp}, s8_rules_test.cpp, contract/serving.toml and its generated files, manifest_writer.cpp, session.cpp, docs/reference/engines/radiance/models/features.md.

## Validation

PR 1
- Unit, with the byte counts in the table above: pool 9216 is refused before the change and passes after it; the recorded pool is 9216 and the recorded floor 54,010,966,016 bytes. The same facts in check mode still refuse. Pool 0, and a pool below two units, also pass.
- Two ranks: the added pool is a rank's, not the total.
- Unchanged: a plan whose first pool is enough is byte-identical, shown for one layout with helpers and one with pool 0.
- Session test with the fake engine: a first plan with experts below the floor leads to a second measurement; equal pools with experts below the floor throw.
- `engine_reason` returns the config refusal and its detail line.
- Card, under a short lease: flashnext-r9700 as shipped, no override, reaches running and answers; the log shows two measurements and a 62,854 MiB pool. One start each of qwen4-r9700-iq4r and flashnext-4gpu, with the same number of measurements as main.

PR 2
- `derived_host_pool_mib` and the refusal, for room above want, between need and want, and below need, with one and two ranks.
- Session test in which available memory falls between rounds: the pool settles and the manifest replays.
- Host KV auto and fixed, with room for the pool but not for both: the full pool, no limit field, a smaller tier. One case in which only the tier would push the room below need: it starts.
- Manifests of the shipped layouts on the present host: no new field, same bytes.
- Card: flashnext-r9700 with the available memory reported to bc-serve lowered through a test facts root, so that the pool lands between need and want: reaches running and answers. Record decode ms per step beside the full pool; no pass limit, the number goes in the PR.

## Effort & Risk

PR 1 S, PR 2 M. PR 1 changes only measuring runs. PR 2 changes a manifest contract, but only when the host is short. Titles: fix(radiance). Neither is queued before the card start.

Until PR 1 is released, a local copy of the layout with a `host-pool-mib` of at least 34,948 starts. 49152 is the value that was run.

## Standards

docs/design/serving-manifest-v2/errors.md for the refusal texts; engines/radiance/components/serving/v2/P1_MEASUREMENT.md for the resource inputs.

## Acceptance Criteria

flashnext-r9700 starts as shipped, with no pool in its file. No first pool value, authored or default, can stop a start that a larger pool would allow. A host that can hold what the card cannot is never refused, and bc-serve says when it had to use a smaller pool. A refusal names the shortage in bc-serve's own output. Layouts that start today keep their pool and their number of measurements.

## Notes

Evidence: #3545 (rad0134 promotion record) has the refused and the overridden start. The numbers in the description are from the plan.json files of the overridden run.

Not in this item: whether the pool should also hold a copy of the experts that stay on the card (about 25 GiB for this layout). It may be what lets the engine move experts without a read from disk. Ask before changing it.

PR 1 stock start on build d6d61084dc46ab951ecefbda4aad0cfa reached running and answered 4 on the R9700. The first measurement kept 9216 MiB and 54010966016 bytes in the plan, used 34953 MiB temporarily, and the second used 62854 MiB. CPU replay of both installed Qwen4 rounds and four installed helper rounds kept all six pool and floor pairs unchanged. The four-card control timed out during startup after its fourth measurement. GPU follow-up paused pending PCIe clearance.

Build 0d90b7be56f131cc0f2fd43c8ffb3fcf served both control layouts from main at c4a24bb22. Both answered 4 for 2 + 2 at temperature zero. Flash-Next on four cards took four measurements, from 9216 to 12034 MiB with 746 then 737 engine units reserved. Qwen4 on the R9700 took two, from 9216 to 0 MiB. All six pool, expert byte and floor triples matched installed 2120.6.4. The installed four-card harness timed out after sizing. A separate 2120.7.0 release check served with a reused 12034 MiB plan.

RSC45 part 2 on provisional Radiance 2.12.1 (1be0ecc87 plus serving changes, build b2bea9351b198501c75bbe83abb3c31a). Flash-Next on the R9700 reached running twice, with the 47.68 GiB table on disk. Each start took two measurements and answered 4 for 2 + 2. With real host facts the pool was 62854 MiB and host_pool_limit_mib was absent. With only MemAvailable lowered to 90000 MiB in a test facts root, the pool and recorded limit were both 48143 MiB. Greedy replies matched over 192 tokens and 54 decode steps, taking 196.31 ms per step with the full pool and 195.98 ms with the limited pool. One sample each. Nine host tests passed, including a falling memory budget, refusal details and replay. Offline replay of measured resource inputs from 20 saved starts kept the original pools.

Build 6ad72360c2dbe9b2f65e3cd33d258ce4 (bc536a528 on provisional Radiance 2.12.1) served Flash-Next on the R9700 with MemAvailable set to 90000 MiB in isolated test facts. Two measurements selected and recorded a 48181 MiB limit and pool, below the preferred 62854 MiB, with host KV 0. Engine resident memory fell from 630 to 609 MiB, so this start did not need the downward retry. A 192-token sample took 54 decode steps at 196.06 ms per step. Qwen27B TP3 with automatic host KV took two measurements, retained 3449 MiB per rank without a limit field and assigned 4708 MiB to host KV. Both answered 4 for 2 + 2. Nine host tests passed, including the controlled retry from 680 to 670 MiB per rank, a recovery that kept the reduced ceiling, and a further shortage at the round limit.

2026-12-24 (AEDT) bigcherry-3: PR 1 is #3559 and PR 2 is #3581, both merged and released. What is left is one start of flashnext-r9700 with the shipped file on a released bundle. The recorded starts on releases used the changed file of #3632. When #3632 is released, its shipped file is that one: one start on that release closes this item.

2026-12-25, closed. flashnext-r9700 started on release 2130.1.0 with the file of that release (only the port differed) and served all loads; it measured, asked for a 62,864 MiB host pool by itself and used it.

## Change Log

- 2026-12-23T02:51:18.597486+00:00 (created-by): Created by bigcherry-3
- 2026-12-23T02:52:00.900420+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:standards, section:acceptance_criteria, section:notes
- 2026-12-23T02:59:10.239630+00:00 (state-transition): State: pending → in_progress
- 2026-12-23T03:28:33.572035+00:00 (updated-by): Updated: section:notes
- 2026-12-23T04:31:15.991686+00:00 (updated-by): Updated: section:notes
- 2026-12-23T05:34:20.412129+00:00 (updated-by): Updated: section:notes
- 2026-12-23T06:32:27.365593+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-23T06:54:14.722456+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:11:06.128774+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:09.887959+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.013510+00:00 (state-transition): State: in_progress → completed
