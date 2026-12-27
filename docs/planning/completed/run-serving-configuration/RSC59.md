---
id: RSC59
order: 3
plan: run-serving-configuration
state: completed
created-at: '2026-12-24T20:43:14.192463+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Turn per-model features into defaults that new models get without regression

## Description

Owner, 2026-12-25: are our features mostly model specific; if so, plan what can be made generic so that all models and new models get them without regression. Also: our enhancements should be on wherever a model can use them, and helpers belong to every mixture-of-experts model.

**Answer.** Mostly no. Of 40 features, 5 are architecture code. The rest is generic code that each layout switches on by hand, so a new model starts without it. The [feature table](../../../evidence/2026-12-25-feature-classes/README.md) shows every feature on every model, checked against start logs.

**What a new model gets today:** prefix cache, snapshots, a RAM cache of a fixed 12 GiB, prefill interleave, exact exchange, automatic draft depth.

**What it misses:** a RAM cache sized to its own cache, nearest resume, the drafter window in snapshots, `overlap`, block verification, exchange tuning. With a block drafter it also gets hybrid lookup, which slowed the three models we measured.

**The aim.** The engine asks what the model and the cards support and turns the feature on. The layout only overrides. A feature that cannot work is off with a reason, and never stops the start.

## Steps

**Scope since 2026-12-25: two defaults, `host-kv-mib` and `checkpoint-draft-window`.** Every other rule in the design below is parked. No rule engine and no new component: each default is decided where its value is already worked out.

1. [x] Feature table and classes, checked against start logs: bigcherry-3.
2. [x] Review of this design by the lead.
3. [x] **RAM cache size**, in bc-serve: merged (#3800).
4. [x] **Drafter window in snapshots**: merged (#3802, rad0142); on by default where it applies since its promotion.
5. [x] Two card starts, joined to other runs on those layouts: `flashnext-4gpu-bf16i8` with no RAM cache stated (about 15.5 GiB must fit beside three helpers, else that layout states 12288), and `qwen4-tp2-xtx-iq8r-r9700-helper` with `checkpoint-draft-window` left out (it states `host-kv-mib: 0`, which stays; decision `on`, the drafter line in the slot log, a prefix hit without a draft refill). bigcherry-4. Both passed on 27 December ([record](../../../evidence/2026-12-28-rsc59-card-starts/README.md)): the RAM cache is 15,912 MiB and fits, so that layout states nothing.
6. [x] Promote rad0142 after its start passes: bigcherry-2 (#3926).

No code is left to write before step 5. Neither change touches a production layout. Review: codex-rum64-212 for the design, bigcherry-3 for the code.

Parked by the lead: trials 3 to 12 and their rules. Dropped until the owner asks: the shared pipelining driver and `bigcherry onboard`. The start report is RSC55.

### Detail of the open steps (27 December, checked against the code by codex-nck13)

For the Qwen4 start, record the effective decision, draft-window slot, reused tokens and no drafter refill on return. For `flashnext-4gpu-bf16i8`, record available RAM after helper reservations, chosen MiB and actual tier status. If the approximate 15.5 GiB does not fit, scope 12288 to this layout and confirm it fits. Require passing starts before promotion. Preserve explicit off and no-drafter controls in the patch tests. Update recipes.toml, patch state, promotion evidence and README, serving default reference and layouts/radiance/README.md. No production YAML change.

## Detailed Solution & Technical Design

Two values change when a layout does not state them. A stated value always wins.

| | RAM cache size (`host-kv-mib`) | Drafter window in snapshots (`checkpoint-draft-window`) |
|---|---|---|
| Today, not stated | 12,288 MiB | off |
| New, not stated | the larger of 12,288 MiB and 1.5 times the card cache | on when a block drafter has its own window, the model has linear state and no snapshot carries that window yet |
| Decided in | bc-serve, when it writes the final manifest | the engine, once, after declare and before the first memory probe |
| Plan key | **unchanged**: the measuring start is the same in both cases | the engine's snapshot size changes where the value turns on |
| Stored plans | **stay valid**; the size is worked out again from the stored measurement | `qwen4-r9700-iq4r` is the only layout it could reach, and it states `false` |

**The manifest must not say more than before.** The writer hashes the provenance (`r.hash = sha256_hex(r.manifest.dump())`, after `measured_host_kv`), so a new sentence in it changes the hash of every layout that states nothing. Therefore:

- When 12,288 wins, the request stays the number 12288 and follows today's path. The provenance text is the same byte for byte.
- When 1.5 times wins, the request becomes `auto` and the result equals a layout that states `auto`.
- The reason for the choice goes only to the start notes (`outcome.notes`), never to the provenance or the manifest.

**No room for a RAM cache.** The existing path stays: size 0 returns `host_kv_off`, bc-serve adds `memory.host_kv_mib=0` and measures again without the staging area. That added value counts as stated, so the new default does not turn the cache on again in the second round.

**Parked.** The other default changes, the start-up rule engine, the shared pipelining driver, `bigcherry onboard` and generated kernels are not work to do. Their design is in this file at commit 8b23ba166.

## Code Samples & Guidance

**Rule 1, `memory.host-kv-mib` not stated.**

```cpp
// serving.h, Resolved: true when nothing stated memory.host_kv_mib (its origin is the schema default).
// Not written to the manifest.
bool host_kv_unstated = false;

// ledger.cpp
Json unstated_host_kv(const HostKvDemand& d, uint64_t fixed_mib, const std::string& auto_expression) {
    if (!d.slot_bytes || !d.block_tokens) return fixed_mib;   // no paged cache: today's path gives 0 and the reason
    // compares what each setting asks for, before free memory and checkpoints limit it
    return host_kv_target_mib(d, "auto", auto_expression) > fixed_mib ? Json("auto") : Json(fixed_mib);
}
// host_kv_target_mib: the target_mib computation of size_host_kv, moved to a function both use

// manifest_writer.cpp, directly before measured_host_kv(r, ...)
if (r.host_kv_unstated) {
    const Json fixed = r.host_kv_request;                     // the schema default, 12288
    r.host_kv_request = unstated_host_kv(demand_of(r, *plan), fixed.get<uint64_t>(), auto_expression);
    outcome.notes += r.host_kv_request == fixed
        ? "host KV tier: not stated; 12288 MiB is more than 1.5x the card cache\n"
        : "host KV tier: not stated; 1.5x the card cache is more than 12288 MiB\n";
}
// measured_host_kv, the host_kv_off return and the provenance line below stay as they are.
```

| Written in the layout | Result |
|---|---|
| nothing | the larger of 12,288 MiB and `auto`, limited by free host memory |
| `0` | off, no warning |
| `auto` | 1.5 times the card cache, as today, also when that is less than 12,288 |
| `12288` | 12,288, as today |
| `2x session` and the like | as today |

**Rule 2, `checkpoint-draft-window` not stated.**

```cpp
// engine.h, beside drafter_window_snap; the capability without the flag
bool drafter_window_optional(const Program& p) const {
    return cfg_.n_spec > 0 && p.drafter.kind == RAD_DRAFT_BLOCK && p.drafter.depth > 0 &&
           drafter_has_window_group(p) &&      // a KV group with drafter && kind == RAD_KV_WINDOW
           !window_snapshots(p, cfg_) &&       // else it is carried already (Glimmer)
           has_linear_state(p) && cfg_.prefix_cache && cfg_.checkpoint_interval > 0;
}
// engine_bringup.cpp: once, after the final n_spec and after declare, before the first
// set_drafter_window_snapshot probe. The scheduler reads the same cfg_ value later.
if (!cfg_.given.count("--checkpoint-draft-window")) {
    const bool on = drafter_window_optional(ranks_[0]->program);
    cfg_.checkpoint_draft_window = on;
    decide("--checkpoint-draft-window", onoff(on), on ? "the drafter keeps its own window" : reason);
}
// A stated value is left alone. `false` never warns. `true` without the capability keeps today's warning.
```

In the same PR `qwen4-r9700-iq4r` states `checkpoint-draft-window: false`. It is the one layout that would change, and its RAM cache and window wait for RSC61.

## Files

- Rule 1: `engines/radiance/components/serving/ledger.{h,cpp}`, `serving.{h,cpp}`, `manifest_writer.cpp`, their tests, `layouts/radiance/README.md`
- Rule 2: `engines/radiance/patches/rad0142_draft_window_default/` (check the number is still free), touching `core/engine.h`, `core/engine_bringup.cpp`, `core/config.cpp` (help text); `layouts/radiance/test/qwen4-r9700-iq4r.yaml`

## Validation

**Rule 1, without cards.** Ledger and writer tests with made-up plans:

| Case | Expected |
|---|---|
| nothing stated, `auto` would be 10,691 MiB (flashnext-4gpu) | 12,288. The resolved hash, the provenance and the manifest digest equal those of main for the same inputs |
| nothing stated, `auto` would be 15,900 MiB | same resolved hash as a layout that states `auto` |
| nothing stated, `auto` exactly 12,288 | fixed path, hash equal to main's |
| nothing stated, too little free memory | the size that fits, with the reason |
| nothing stated, room for nothing | `host_kv_off`, one more measurement with 0, no third |
| nothing stated, no paged cache | 0 with the reason, no warning |
| `0`, `auto`, `12288`, `2x session` | hash equal to main's |
| a stored measurement from before the change | reused; the plan key is unchanged |

The first case runs on the real `flashnext-4gpu` layout, not only on a made-up one.

**Rule 2, without cards.** Declared models with: block drafter with a window and linear state (on), the same with no linear state (off), a window the model carries anyway (off, still carried), no drafter, a serial drafter, prefix cache off, checkpoint interval 0. For each: not stated, `true`, `false`. `false` in the YAML must count as stated; check this first, because the option is a flag. The first memory probe and the scheduler must see the same value.

**Both.** Explain or declare every layout before and after. Only `flashnext-4gpu-bf16i8` may change (RAM cache about 15.5 GiB, a test layout). All five production layouts: no difference at all.

**On cards.** One start of flashnext-4gpu-bf16i8 to confirm that the larger RAM cache fits beside three helpers, added to a run that is needed anyway. If it does not fit cleanly, that layout states 12288. No other card time.

## Effort & Risk

Small. Risks:

- Rule 1 takes more host memory where 1.5 times the card cache is more than 12 GiB. The expert pool comes first and the size is limited by free memory.
- A changed provenance text would change the hash of layouts that should not move. The hash comparison on flashnext-4gpu catches it.

## Standards



## Acceptance Criteria

- [x] Every feature is classed with the condition that enables it.
- [x] A model that states nothing gets a RAM cache of at least today's size, and of 1.5 times its card cache when that is more.
- [x] A block drafter with its own window keeps it in snapshots without a line in the layout.
- [x] A stated value always wins; a stated off gives no warning.
- [x] The start log names each of the two values and why.
- [x] No production layout changes, shown by comparing manifests and engine settings before and after.
- [x] No rule reads a model, container or layout name.

Checked 2026-12-28 (bigcherry-2): rule 1 by the `bc_serving_test` and `bc_session_test` cases of #3800; rule 2 by `rad0142`'s
`fleet_config_test` and `sched_test` cases, which CI now runs (`scheduler_burst.py`); the start log and both rules on cards by
the [step 5 record](../../../evidence/2026-12-28-rsc59-card-starts/README.md); production layouts by #3800's review
(`flashnext-4gpu` keeps 12,288 MiB) and because every production layout with such a drafter states the setting.

## Notes

2026-12-25: written by bigcherry-3. A second, independent survey by a planning agent agreed with the feature table and corrected two entries: the RAM cache default is a fixed 12 GiB and not `auto`, and Qwen4 and Flash-Next cannot use an uneven split. Both were then confirmed in the code.

2026-12-25, correction to flip 1 (RAM cache sized `auto`). `auto` is 1.5 times the GPU pool. The Flash-Next layouts with helpers now have a pool of 524,288 tokens, so `auto` gives 786,432 tokens (10.44 GiB with int8). The fixed 12 GiB holds 904,328 tokens on one engine card and 854,436 on two. The flip would make the RAM cache smaller there; only flashnext-4gpu-bf16i8 would gain (607,320 to 786,432 tokens). New rule: `auto` becomes the default for models that state nothing, and in the same PR every int8 Flash-Next layout that relies on the fixed size states `host-kv-mib: 12288`, so nothing shrinks. flashnext-4gpu-bf16i8 takes `auto` after a check of free host memory. The change of these layouts needs the owner's order.

2026-12-25. One remaining step: `feature-defaults` with the rules that are already proven (RAM cache size and the drafter window; step 5 and the first flips), bigcherry-2 after RSC48. Trials 3 to 12 are parked by the lead. The start report is RSC55. The shared pipelining driver (step 7) and `bigcherry onboard` (step 8) are dropped until the owner asks for them.

2026-12-25, scope and pseudocode cut to the two proven defaults after codex's review. The earlier pseudocode still switched on parked rules and warned when a layout said off. The rule engine, its component and its tests are not built: two decisions do not need one. The correction of flip 1 above changes with it: the int8 Flash-Next layouts do not have to state 12288, because the default is now never less than that. So this needs no change to a production layout and no owner's order. The sections on the other flips, helpers, pipelining, onboarding and generated kernels stay as a record and are not work to do.

2026-12-26, correction on rule 2 (drafter window in snapshots). The statement above that `qwen4-r9700-iq4r` is the only layout it could reach is wrong. Five more test layouts have the block drafter and state nothing: `qwen4-r9700-iq4r-2xtx-helpers`, `qwen4-r9700-iq8r-2xtx-helpers`, `qwen4-tp2-xtx-iq4r-r9700-helper`, `qwen4-tp2-xtx-iq8r-r9700-helper` and `qwen4-tp2-xtx-iq8r-r9700-6900xt-helpers`. They take the new default. Their checkpoint slot grows, so the engine refuses a stored plan once (`BC_CFG_PLAN_MISMATCH`, checkpoint slot) and bc-serve drops that entry and measures again. No production layout changes: the two with this drafter beside linear state already state `true`. The card start for rule 2 is `qwen4-tp2-xtx-iq8r-r9700-helper` with nothing stated: decision `on`, the drafter line in the slot log, a prefix hit without a draft refill.

Rule 1 is reviewed (#3800): under a site hard cap on the RAM cache the default stays 12,288 MiB. Rule 2 is reviewed as an experiment (#3802); it becomes a default after its card start.

## Change Log

- 2026-12-24T20:43:14.192463+00:00 (created-by): Created by agent
- 2026-12-24T20:43:25.366711+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
- 2026-12-24T21:12:33.358285+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:code_samples, section:files, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-24T21:14:00.825737+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-25T10:06:21.407200+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:11.682040+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:10:39.147597+00:00 (updated-by): Updated: section:steps, section:code_samples, section:files, section:validation, section:acceptance_criteria
- 2026-12-25T11:10:39.222960+00:00 (updated-by): Updated: section:notes
- 2026-12-25T11:16:05.848874+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:effort_risk
- 2026-12-25T13:56:29.351009+00:00 (updated-by): Updated: section:notes
- 2026-12-25T23:36:49.020736+00:00 (updated-by): Updated: section:steps
- 2026-12-27T13:23:00.896714+00:00 (updated-by): Updated: section:steps
- 2026-12-27T17:47:00.309543+00:00 (state-transition): State: pending → completed
