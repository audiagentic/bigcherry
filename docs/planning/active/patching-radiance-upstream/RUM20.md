---
id: RUM20
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T10:54:05.412685+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# RUM16 Delivery B: serving contraction and placement-policy follow-ons

## Description

Delivery B under RUM16 (RUM19 superseded; remaining A execution work owned by RUM25/26, RUM14 and RUM17): serving contraction S1-S3 (RSC29 transferred), RUM32 native providers and RUM26 private-symbol cleanup are separate delivery owners; B covers RHP01 expanded observations, RHP09 calibrated policy, RHP11 existing migration failures and RHP12 dynamic qualification. RUM26/RCS27 retain the performance-preserving expert rows needed for static W4/IQ8R now, not broad provider replacement. RHP13 stays deferred until measured need AND owner approval AND RHP09/11/12 gates; no adaptive or cross-owner promotion without existing gates.

## Steps

- [ ] B1. Finish the serving authority audit. Delivered deletions: P1 ingestion wrapper (#2743), duplicate memory.tail_budget_mib (#2751), version-4 cache reader and unowned plan_cache_store (#2757), fake-engine manifest entry (#2758), offline calibration-ingest command (#2756), golden generator (#2263). Kept on purpose: the measuring draft, measured final and stored replay documents, and the two caches (plan_cache keyed by measured plan identity with owner provenance; stored_manifest_cache keyed by static inputs for restart). Delivered: the owner-planning function is extracted (`plan_owner_map`, one implementation with `build_manifest`), so v2/p1_producer.cpp no longer builds a temporary full manifest (live policy, histogram, S10 and read-back are skipped); strict decode and planner agreement still run, and manifest_writer_v3_test compares the owner map and helper settings byte for byte with the built manifest (the test fixture layout; the other shipped layouts are not enumerated by a test). Open: (2) the measured-reserve audit (architecture VRAM reserves in archs.yaml; the driver-derived pin cap and the calibrated host reserve stay).
- [ ] B2. (Matrix written: docs/evidence/2026-12-15-rum20-b2-audit; no delete today, all nine patches retained after external review; rad0074 has no safe contraction (planned bytes are not per-group token capacity); reserve literals deferred; plan key stays build-free; card evidence outstanding.) Field-level audit of the native measurement, manifest, cache, admission and live-room consumers against what is already native (rank demand from measured rank facts, RUM36 engine-first remeasure, plan cache v5 with BDF and claimable-bytes checks, pre- and post-helper live-room checks): for each field and for each of rad0011, rad0070, rad0073/74, rad0076/78/79, rad0082, rad0083 record delete, contract, retain or defer, with the native successor or the exact missing capability, a test and a rollback. Contract only where exact parity is proved; separate required integrity evidence (owner measurement provenance in the plan cache) from build provenance that must not decide compatibility. Do not design another selector, capacity planner or owner map.
- [ ] B3. Consume, do not reimplement: the calibration store, progress line and latch (#2819, #2831, #2833 and the qualification follow-ons), RUM38 IQR helper receipts and RUM36 engine-first remeasure. RHP01/09/11/12 keep their own safety, policy and performance gates and evidence; RUM20 preserves those gates and references them when a change touches them, and is not blocked on RHP programme completion. RHP13 stays deferred without evidence and approval. One ABI change at a time; no new planner or automatic move policy.

## Detailed Solution & Technical Design

Consume RSC35's hot-XTX/cold-helper placement and measured-capacity work as additional test cells of the transferred RSC29 S1-S3 serving contraction. RSC29 is superseded; this item is the active owner, not a reason to reopen RSC29. Use native Engine::plan, VramFacts and final rank split, components/serving/rank_demand.cpp decode_engine_rank_demand and plan_cache_store_owned, sealed native YAML/manifest admission and existing owner map. Measure actual per-BDF weight/KV/resident/host/transient allocations; claimable_bytes is raw free, not available KV after reserves; retain rad0011 refit/admission until exact equivalent. RSC35 fit_context/capacity and audit_placement are diagnostic consumers only; graduate or retire estimates once native receipts suffice. Existing RHP01/09 observation and calibration, RHP11/12 safety and RUM32 provider migration own their respective changes. Qualify cold-first vs hot-first and head/tail vs share-based helper allocation from real route/issue/PCIe evidence, not equal expert counts; verify actual hot local residency on both TP shards. No new live moves or automatic policy promotion. Only after Delivery A, except coordinated read-only evidence and actual missing native cells; RHP13 existing re-entry holds remain.

## Code Samples & Guidance



## Files



## Validation

Each reduction has a native successor or a stated remaining delta, exact evidence, the archive intact, no default or capability changed without owner approval, and a lower maintained footprint.

## Effort & Risk



## Standards



## Acceptance Criteria

Single config/plan/fact/policy owner; no second manifest, allocator, version/digest fingerprint or cache invalidation policy. Step 9 closes on an audit: every currently used plan, receipt, cache, admission and live-room field has its producer and live consumers listed and each candidate carries a delete, contract, retain or defer decision with its native successor or exact missing capability, a test and a rollback. A documented no-safe-contraction outcome is a valid close; a lower maintained footprint is required only for the contractions that are made. Where a contraction is made: cold, cached, failed-admission and last-good-plan restart; all shipped YAML, exact rank/BDF bytes, skewed eight-slot shared KV, helper exact-once/drain and power restore pass on the installed baseline; every removed file has an identified reader replacement, deletion register, rollback and observed footprint change. Native refit/admission/lifecycle and all RHP gates are preserved until equivalent; unverified cells are named, not claimed.

## Notes

RUM22 IQ2 static model enablement remains ahead of unrelated B refactors on the helper critical path; do not make B a dependency of RUM22 or divert its necessary kernel/fit work. Independent scoped work only with lead coordination.

RSC35 owner correction: eight active streams share the native carved KV pool; do not partition into eight equal contexts or equate agent count to engine slots. 8/8 and 16/8 layouts use authored per-stream caps 1,000,000 and 500,000 respectively with eight engine slots, subject to real native admission. The corrected diagnostic separates cap from shared-payload estimate; use native plan, rank/BDF receipts and rad0074 capacity report to determine actual available capacity. Verify skewed mixed-length streams, single long stream, prefix reuse and exhaustion/refusal, no fixed quota or secondary planner. Preserve RUM16 delivery order; RUM19 is historical.

2026-12-13 B1 audit (GPT read-only, then checked by caller): done card-free, no ABI change: unused P1 file-ingestion wrapper deleted (#2743), the duplicated memory.tail_budget_mib deleted (#2751). Open candidates, none dead yet: (1) the P1 producer builds a whole temporary measuring manifest only to read its owner map (v2/p1_producer.cpp); the owner policies, helper archs and budgets it needs come from the decoded manifest's helper settings, so the contraction is to extract a function in manifest_writer that plans owners from the resolved inputs and call it from both places (CI-loop work, behaviour must stay byte-identical on the shipped layouts); (2) plan_cache_store (unowned) has only test callers but its test is the sole coverage of the version-4 cache reader that calibration ingestion still reads, so the reader migrates first; (3) version-keyed cache identity and the two cache versions, and the fixed host pin reserve and arch reserves (serving.cpp, archs.yaml) are owner-rule concerns to replace with measured limits (B2). Real-engine admission before and after helper startup stays. B2 waits on native per-rank weight, resident, transient and shared-KV facts being equivalent.
2026-12-13 B1 dispositions: done: the version-4 cache reader, the unowned plan_cache_store and the optional native snapshot are gone (#2757), the fake engine no longer has a manifest entry (#2758), the offline calibration-ingest command is deleted (#2756). Kept on purpose: the measuring draft, the measured final and the replay draft are three different documents (measuring role, measured role, stored replay), so they are not one build to collapse; the plan cache (keyed by measured plan identity, with owner provenance) and the stored-manifest store (keyed by static inputs, for fast restart) answer different lookups, so merging them would change restart behaviour for no deletion. Remaining B1 candidates are the P1 temporary owner manifest and the fixed reserves, both waiting on B2.

2026-12-06 re-plan: run as a contraction onto native Engine and Fleet facilities, not as new policy development. First targets to audit (about two thirds of component code is serving): session.cpp, contract/registry.cpp, manifest_writer.cpp with v2/manifest.cpp, plan_cache.cpp with stored_manifest_cache.cpp, session_fake_engine.cpp, the worker policy driver and effect files, and host live-room measurement (v2/p1_live_room.cpp, session.cpp). None is shown replaceable yet. Small verified candidate: the historical ownership golden generator serving/golden/gen_golden_main.cpp (keep the golden and its test). Two GPT audit attempts did not finish the serving area, so it still needs reading.

## Change Log

- 2026-12-02T10:54:05.412685+00:00 (created-by): Created by agent
- 2026-12-02T10:54:24.017472+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-02T21:24:28.503448+00:00 (updated-by): Updated: section:description
- 2026-12-02T21:24:35.872484+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-12-02T21:26:30.106037+00:00 (updated-by): Updated: section:notes
- 2026-12-04T12:15:12.868863+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-04T12:34:01.162358+00:00 (updated-by): Updated: section:notes
- 2026-12-05T23:43:42.155571+00:00 (updated-by): Updated: section:notes
- 2026-12-06T13:23:46.145616+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-14T13:58:51.322161+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
