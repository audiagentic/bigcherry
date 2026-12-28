---
id: RHP13
order: 40
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-11-01T22:51:59.877467+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: L
---

# Stage 4: one allocator for engine, host and helper residency (managed radiance core/place patch)

## Description

**Merged into [RUM57](../../active/patching-radiance-upstream/RUM57.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Owner direction 2026-11-01: heat-map allocation must drive placement in all scenarios through one allocator. Today the radiance engine's heat engine (core/place/heat.*, planner.cpp, mover.*, core/engine.cpp tiering_dispatch) moves experts live between its host pool and its own VRAM (one serving run: 2,720 promotions, 215 demotions, ~2,500 slots lent from the KV cache), while the helpers own almost every expert (24,571 of 24,576) statically and the engine skips them (R3_MOE_WORKER_SKIP_OWNED). Stage 4 extends the stage 1-3 placement authority to engine-executable experts and host-backed residency, so experts can move helper->engine and engine->helper live.

## Steps

A (design only while deferred): inventory native MoveUnit/SlabClass/ResidencyTable, helper ACTIVE owner map and physical bytes; no movement. B: reservation receipts, source/destination peak, KV/arena loan reclaim; RUM16-S owns static admission. C: RUM14 selected materialisation for all TP shards and complete helper expert; no owner change until exact byte/layout tests pass. D: extend existing engine participant to reserve/ready/abort/retire; keep local-owner prohibition until complete. E: forced both directions with all-rank readiness, old tickets drained, fault injection at each transition; independent RHP12. F: adapt from RHP09 cost replay only after forced qualification and owner approval. G: optional shared background transfer admission after RSC30, measured contention required. H: helper host/CPU tier only if measured remaining need. Each slice is an independent PR with predecessor acceptance, tests and rollback; allocate formal child IDs at execution re-entry, not while deferred. First prove static TP2+helpers on supported model. Existing measured need and RHP11/RHP12/RHP09 re-entry gates remain.

## Detailed Solution & Technical Design

The allocator distinguishes execution owner, physical residency and the immutable weight source. The engine mover keeps providing local host<->VRAM mechanics; helper movers (RHP06) keep remote host->VRAM uploads; the common allocator decides both, and RHP11 epochs govern execution-site changes. The engine side must allocate weights its original skip-owned plan never loaded, accounting for the KV-cache and activation-arena slot loans. Changes to radiance core/place (incl. bc_moe_remote_place.h) go through a package-only bigcherry patch.

Separate global (model, layer, expert) execution owner from per-rank physical residency and immutable file backing. Export immutable versioned snapshot with slot stride, tier, valid copies, reservations, in-flight/retiring allocations, loan type, measured costs and eligible kernel/row capabilities. Reuse native HeatEngine fast local policy; slow cost controller proposes owner changes and local envelopes, not a second allocator. Native Mover::issue/promote_to/drop/retire handles shadow/quarantine: permanent host promotions may release backing; flex loans retain backing, copyless reclaim; D2H only when unique source requires it. Use native weight declarations + RUM14 loader for whole helper expert or all TP shards; do not treat a skip-owned mapped placeholder as resident. Stage bounded destination slots before commit, verify every plane/all ranks, reserve budget against old+new and retire source only after old StepTickets drain. Reuse worker_epoch journal, change local-owner prohibition only after capability and readiness proof, and publish native residency and owner generation at same admitted boundary; abort before commit, recover forward after. No hot-path virtual dispatch or new HIP sync.

RV4928/4929/4932/4934: one placement authority coordinates native participant allocators; no second pointer map. Residency fixed Program handles; skip placeholder never readable. C requires all-rank declared slots, RUM14 selected materialiser and RUM17 actual format/role admission. Serialize native Mover/recall with existing rank writer and epoch. Reserve actual old+new physical charges, abort full-capacity exchange without staging, readiness every plane/rank; commit journal then mark old RETIRING, reclaim only after old consumption and genuine reopened_exactly ACK. Postcommit recover forward. G optional copy admission after RSC30/measurements, KV lifecycle independent.

## Code Samples & Guidance

Conceptual only: snapshot = native_residency_view + owner_generation + physical_budget_receipts; intent = (expert_key, expected_epoch, owner_to, placement_to, bytes, gain); reserve -> materialise -> ready(all ranks) -> quiesce -> commit -> retire -> reopen. Extend existing structs, never duplicate pointer map or journal.

## Files

Native core/place/{planner,heat,mover,stager}.*, core/runtime/residency.h, core/engine.cpp tiering_dispatch, engine_bringup.cpp, expert_memory.h; BC rad0002 bc_moe_remote_place.h / abi/bc_moe_remote.h, moe-remote worker_epoch.h, engine_rank_coordinator.h, worker_move_slots.h, worker_policy_*; serving ledger/manifest; RUM14/RUM16. Use managed patches only.

## Validation

Card-free allocator tests across tiers; replay of moves helper->engine and back with exact routing identity; RHP06-style forced churn across tiers; RHP12 gate on every declared layout.

Add card-free native materialiser subset/whole/shard parity, no-op plugin parity, physical slots/backing charge/loan recall, stale generation and phase/report loss, all-rank reserve and readiness, failure injection at reserve/upload/quiesce/commit/retire, exactly-once route contribution and poisoned retired slots. GPU arms static/local mover vs helper-only vs shadow vs forced vs adaptive; fixed arrivals, equal capacity, matched kernels, P50/P95/P99, KLD, PCIe bytes/token and peak RAM. Reuse RHP12 thresholds, do not relax failures.

RV4929/4932: full occupancy refusal, bounded staged cycle, partial reserve rollback, all-rank selected load, stale candidate/local mover conflict, delayed readers and lost reopen ACK; exact charge/ptr generation, no stale/duplicate contribution; existing RHP12 gates.

## Effort & Risk

High: dynamic materialisation changes rank allocation and execution ownership, not just pointers. Independently qualify each slice and retain old static placement as rollback; never undo committed epoch while old readers survive. No helper-side allocator replacement without measured equivalence.

## Standards

Use native ResidencyTable lookup/epoch/changes, MoveUnit/SlabClass, Mover quarantine/loan, RUM14 selected materialiser and existing worker_epoch coordinator; no second pointer registry, scheduler or allocator. Snapshot/readiness APIs remain versioned and bounded, no hot-path host waits or new device copies. RUM16 owns patch contraction; RHP12 owns gates.

## Acceptance Criteria

Experts move between engine and helpers without restart with correct budget accounting (including KV and arena loans); one allocator decides all tiers; RHP12 gate passes.

One authority per execution owner and physical allocator; measured reduction in critical path or capacity with no safety/quality/latency regression. Existing hold and deferred state stay until measured need plus RHP11/12/16 gates; no RSC30 or REL01 scope expansion. Prove retirements via RUM16 actual deleted anchors/LOC and disabled equivalence.

## Notes

Depends on RHP11, RHP06 and RHP04 stage 3. Plan source: GPT staged plan 2026-11-01. Supersedes the tiered host-cache part of RHP07.

Target-version coordination (RV4226, November 18): RUM05 implements this item's unified-residency goal on upstream 2.x by extending native fleet claims with helper reservations and one immutable placement view. No competing allocator or duplicate helper-byte subtraction. Reuse RHP04/RHP09 calibration; keep the initial bump's ownership policy unchanged and scope multi-model reclaim to RUM10 after RUM09. Existing item acceptance/state is unchanged.

Astra RV4229 supersedes the initial migration reservation suggestion in RV4226: target single-model Fleet bypasses its broker. RUM05 preserves existing measured per-BDF admission, exact ordered child-local devices in normal/offline paths and disjoint engine/helper cards. Do not add unused Fleet::grant hooks. RHP13 dynamic tier moves retain their own scope and gates; shared fleet reservations/reclaim are optional RUM10 after a real co-residency requirement.

2026-11-30 RV4817: defer, not abandon owner direction. RUM05 admission does not deliver live tier moves. Retain all original design and acceptance, plus RHP07 conditional host cache and CPU-vs-copy admission design. Reopen only with measured capacity or critical-path need after RHP11/RHP12/RHP16 safety/quality gates, reuse native HeatEngine and epoch authority, no duplicate allocator or unused Fleet grant hooks. RSC26/RSC27 release scope unchanged.

RV4912 review covers design refinement for deferred RHP13 (no new active review on deferred parent). Stage A/B may be planned and card-free research under active owners; do not interpret design as permission to enable movement.

RV4915/RV4916: RSC29 static config, native plan receipt and admission consolidation transfer to active RUM16; RHP13 owns only dynamic expert/helper reservations, residency and ownership. RHP09 now owns calibration and adaptive policy (formerly RHP16). No scope or state change to RSC30; no live ownership until RHP11/RHP12 and measured need.

RV4921: RUM17 gates each checkpoint/format and role before dynamic placement; RHP09 cost calibration, RUM14 materialiser and RHP12 qualification reused. Design for Qwen35 IQ8R/FP8, Flash-Next W4 and DeepSeek IQ2_XXS. Native table/stride and all TP shards vs complete helper weight are separate representations; do not hardcode model geometry or copy quant codes as though layouts interchangeable. Keep Engine/host/helper residency generic; separate immutable Engram backing and KV/activation transfers, budget measured peak. No new implementation or release dependency; deferred state/hold unchanged.

RV4934 current dependencies override historical RHP04/06/16: RHP09 policy, RHP11 mechanics, RHP12 independent gate, RUM14 loader, RUM17 per-role admission, RUM16 static admission. One decision authority with existing physical allocators satisfies owner intent. Deferred, no execution or measured-need/owner re-entry waiver.

RUM19 shared native execution is mandatory prerequisite for re-entry, in addition to measured need, RHP09/11/12 and owner approval. Location/ownership changes must not change expert implementation; native declarations, provider-selected rows, RUM14 materialisation and participant physical allocators on both sides. No custom helper compute or second pointer registry. Deferred status unchanged.

Helper-first: deferred ownership refactor remains after RUM19 static model release, measured need and RHP09/11/12 plus owner approval. No unified owner movement, helper host/CPU or global transfer scheduling in initial native helper migration.

## Change Log

- 2026-11-01T22:51:59.877467+00:00 (created-by): Created by agent

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:58.493983+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4226
- 2026-11-18T01:41:19.665983+00:00 (updated-by): Updated: section:notes
- RV4229
- 2026-11-18T02:21:21.425473+00:00 (updated-by): Updated: section:notes
- RV4817
- 2026-11-30T01:59:57.012749+00:00 (updated-by): Updated: section:notes
- 2026-11-30T02:04:20.609869+00:00 (state-transition): State: pending → deferred
- 2026-12-02T00:44:02.769141+00:00 (updated-by): Updated: section:steps, section:files
- 2026-12-02T00:44:21.655377+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples
- 2026-12-02T00:44:41.153431+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria, section:notes
- 2026-12-02T01:01:38.261967+00:00 (updated-by): Updated: section:notes, section:effort_risk, section:standards
- 2026-12-02T01:05:11.345647+00:00 (updated-by): Updated: section:steps
- 2026-12-02T02:11:07.138713+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:49:03.492453+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:49:11.312557+00:00 (updated-by): Updated: section:validation
- 2026-12-02T02:49:19.023160+00:00 (updated-by): Updated: section:notes
- 2026-12-02T05:08:12.873486+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:02:04.292413+00:00 (updated-by): Updated: section:notes
- 2026-12-28T03:24:15.534888+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:19.304016+00:00 (state-transition): State: pending → superseded
