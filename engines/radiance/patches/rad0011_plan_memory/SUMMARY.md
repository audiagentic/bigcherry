# rad0011_plan_memory

**Status:** validated
**Plan item:** RSC03/RSC45

## Summary

The engine's own memory plan (`Engine::plan()`) as a serving manifest v1 `EnginePlan`, measured or checked, through the
shared v1 library `bc_serving_v1`.

- `radiance … --plan-memory FILE` runs start-up as far as `plan()`, writes what it sized (host consumers the engine pins,
  the checkpoint store's slot, floor and want, one full-length session's KV, the per-card VRAM split including the
  resolved KV budget `kv_resolved`, and the expert plane, each with the engine function it came from) as v1 JSON through
  the generated encoder, prints what its start-up took from the host before the plan (`engine start-up took N MiB of MemAvailable`: the fall of
  MemAvailable since its first line, read at the end of the VRAM split before any pool is allocated, so page cache and mapped files do not count; for bc-serve's host ledger), and exits before any weight is loaded or the KV cache and arenas are allocated. bc-serve uses it
  as a measured fact, cached by container, engine build, card and planning inputs.
- An engine started from a measured manifest (`radiance --manifest M --role engine`, rad0070) checks the plan that manifest
  carries: rad0070 hands over `engine_view`'s expected plan, and right after the VRAM split and **before any pool is configured** the live plan is checked against it (spec
  section 5.2): stable facts by exact equality (`BC_CFG_PLAN_MISMATCH`, exit 2) and admission on the live split: the
  experts keep their floor and the statics, experts, staging and resolved KV fit the card
  (`BC_CFG_ADMISSION_REFUSED`, exit 4). No amount of KV is required (RSC17): the line reports the resolved KV in
  full-length sessions. The result is printed once:
  `plan check: admitted` with its margins, or the refusal in the shared `radiance: config: CODE (RAD_E_X, n)` format.
  There is no flag that supplies an expected plan
  (the interim `--plan-check FILE --plan-check-floor-ppm N` were removed by RSC08 S3), so the check cannot be skipped or
  pointed at another plan: a start without a manifest checks nothing, and a start from a manifest checks its plan.

## Outcome

untested: package and card-free tests exist; the plan check has not yet run on hardware (a fresh plan, a restart that is
admitted and a one-byte drift that is refused), nor an identity run against main.

## Detail

See below.

## What it does

`core/bc_plan_memory.{h,cpp}` (created by the patch) retains native plan integration. The engine-independent `bc_plan_check.{h,cpp}` lives in components/serving and rad0070 links its implementation once into rad_core. The flags, checks and wire contract are unchanged. Upstream files gain
only thin calls: `core/main.cpp` one include and one call that takes `--plan-memory` off the command line **after** rad0070's
manifest reader has run (the reader decides measuring or serving from that flag and hands it on) and arms the check from the
manifest's plan; `core/engine_bringup.cpp` one include, one call at the end of `plan()`'s VRAM split that
records (and, started from a measured manifest, checks) its sizes, and one call after `plan()` in `start()` that writes the plan and
exits; `core/CMakeLists.txt` includes BigCherry's `components/serving/bc_serving_v1.cmake` and links `bc_serving_v1` into
`rad_core`. The build tool passes that file as `-DBC_SERVING_V1_CMAKE` (engine.toml `repo-paths`); without it configure
fails closed. Without the plan flags the calls do nothing.

The query runs the engine's real bring-up up to `plan()`, so it needs the engine card: bc-serve runs it on the serve
path, under the launch's own lease, never from `--explain` or `--dry-run`.

## The KV share (RSC17)

At the end of the VRAM split the refit raises the KV share toward one full-length session or the calibrated
`kv_backing_floor.fraction_ppm` of the KV ceiling, whichever is larger, as far as the experts can give above their
floor. This is a preference: a card that cannot reach it gets the largest pool that fits and starts. rad0074 reports
what the pool holds.

## Per-rank usable memory (RSC17)

With `--plan-memory-ranks`, each rank's `required_bytes` and `fixed_bytes` count every cost the engine's VRAM budget
counts, from that rank's own facts: activation arena, step staging, hardware queues, resident queue scratch, expert
prefetch ring, unified-memory host pool, prefill staging, and (in `required_bytes`) the two pools of its own split.
`claimable_bytes` stays the card's measured free memory, which the stored plan's per-card `free` must equal.

For routed models the rank receipt also records `expert_plane_bytes` (this rank's usable ledger less non-expert fixed costs and resolved KV, independent of the provisional helper-owned expert ceiling) and `expert_unit_bytes` (the rank's largest laid-out routed unit). These are measured after rank split and let the session derive a common engine reservation from the limiting rank. Dense models report a zero routed unit; only an MoE engine with positive per-rank units can supply expert ownership.

New receipts also record `expert_spare_bytes` from the rank's placement facts. During the engine-first remeasure, the session subtracts that space before dividing by the expert unit and checks the reservation against the full KV budget. Older receipts continue to use the gross plane. The all-or-zero resident expert certificate is unchanged.

The start-up log gets one `rank ledger` line per rank and one naming the limiting rank. Usable memory follows the
budget's rules (`core/mem/vram_budget.cpp`): free, plus the engine's held-out allocation, less the driver drift and the
rank's reserve (the larger of its headroom and the host's share on integrated graphics), and never more than free. A
fleet grant, less the drift, stands for the card. The margin is usable less required; the limiting rank has the least
(equal margins: the lower PCI address). No budget, allocation or per-step code changes.


## Measuring a tiered expert pool (RSC45)

The first pool can leave too many experts for the card. In measurement mode only,
the engine can increase the trial pool per rank to fit the remaining experts
beside one session. It reserves two expert units and accounts for separate MiB
rounding of weights and cache. The record keeps the requested pool and its
original expert floor. The owner measures again with the derived pool and
refuses to seal a plan that still falls below its floor. Live admission and
plan checks use the configured pool throughout.

### RSC45 validation

On the R9700, installed 2120.6.4 refused the shipped Flash-Next layout during
measurement. The new build `d6d61084dc46ab951ecefbda4aad0cfa` started the
unchanged layout and returned 4 for 2 + 2 at temperature zero. The first plan
kept the configured 9216 MiB pool and 54,010,966,016 byte floor while sizing
with 34,953 MiB. The second used 62,854 MiB and served with the 47.68 GiB
n-gram table on disk.

The five focused serving tests passed. The fake engine covers a short first
round, refusal when the second is still short and a two-line config diagnostic.
CPU replay of six installed measurement records left all pool and floor pairs
unchanged, including the zero pool on Qwen4 and four rounds with Flash-Next
helpers. The installed helper run exceeded the test harness timeout after
its fourth measurement.

Build `0d90b7be56f131cc0f2fd43c8ffb3fcf` served both controls with the layouts
from main at `c4a24bb22`. Each answered 4 for 2 + 2 at temperature zero.
Flash-Next on four cards took four measurements, from 9216 to 12034 MiB with
746 then 737 engine units reserved. Qwen4 on the R9700 took two, from 9216
to 0 MiB. All six pool, expert byte and floor triples matched installed
2120.6.4. The separate 2120.7.0 release check served with a reused 12034 MiB plan.

### NCK22 single-rank helper capacity

A helper measurement can initially leave few experts on the engine. The reservation must describe what the engine can keep after reassigning experts. Nano rounds the total pool down to whole MiB, preserves the resolved KV pool, then subtracts static weights and the difference between the full expert floor and payload. The resulting byte count can only lower the rank ledger's expert capacity. Apply it only to a single engine rank with helper-owned weights skipped. Shadow, mask-only and ordinary local runs retain their previous calculation.

The composed fixture checks an exact fit, a one-byte rounding boundary, a fully assigned pool and the handoff conditions. For a live check compare the sealed engine reservation with usable slab slots after shadows, and check the mover counters through cold prefill and decode.
