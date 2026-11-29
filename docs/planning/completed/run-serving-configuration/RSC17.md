---
id: RSC17
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-11-27T03:42:00.914197+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Shared KV startup capacity: per-rank memory ledger and exact page geometry

## Description

Revised 2026-11-29 against the bc-radiance 2030.8.0 baseline (docs/evidence/2026-11-29-tp3-27b-baseline-2030.8). The current engine already sizes each tensor-parallel rank's KV from its own free memory (rad0029): 27B on three cards holds 1.44-1.60 million tokens against 0.75-0.98 million under a common split. That gain is delivered and is not counted again. No new allocator, scheduler, capacity mode or receipt schema. What remains: make the per-rank usable-memory figure complete, make page arithmetic exact, and change the startup ordering only if it is shown to refuse a feasible layout. Extra capacity from this work cannot be estimated before the limiting rank's margin is measured; zero is a credible result, and a correction may lower a reported figure. Budgets are re-derived at every start from live memory, the model, rank order, KV format and layout. No change may reproducibly slow decode (1/2/4/8 streams) or prefill and first-token time.

## Steps

1. Per-rank usable memory. The rank report in managed patch rad0011 (bc_plan_memory_note_ranks) sums arena, staging, queues and stage, and omits the queue scratch and expert prefetch costs that the engine's VRAM budget counts (VramFacts queue_scratch and prefetch); it also reports free memory as claimable. Reuse the native budget's costs and reserve rules at the same measurement point, without double subtraction, and report each rank's margin and the limiting rank. Prove with card-free fixtures: unequal ranks, scratch, prefetch, reserve, MiB boundaries, changed device order. No allocation or per-step change.
2. Exact page arithmetic. KVManager::paged_split estimates the token count with fractional per-token cost and integer block division. Make feasibility and its inverse exact per page group (block 16: 65 tokens need 5 pages, so sessions of 65 and 1 need 6). Boundary tests at 16/17, 64/65, several groups, empty groups, windows, fixed pools. No new allocator or block-table change.
3. Startup ordering, only if reproduced: with a fixture from step 1's ledger, show that the common-floor refit refuses a layout the per-rank split would serve; apply the smallest reorder, keeping one budget calculation and the live check. Otherwise close this step without code.
4. Check planned, allocated and backed capacity against each other through existing interfaces. Record provenance; no digest or identity check gates startup.
5. If any allocation changed: one installed start per production layout plus same-day mirrored pairs (decode 1/2/4/8, first token at 2K/8K/32K) and report the realised token gain, including Flash-Next on its own.

## Detailed Solution & Technical Design

The earlier design (versioned capacity receipt, shared-capacity target and new contract) is withdrawn; see Steps. Relevant code: managed patches rad0011 (rank memory report) and rad0029 (per-rank split), core/mem/vram_budget.cpp, core/mem/kv.cpp (paged_split, pool_mib_for_tokens), components/serving/v2/admission.cpp (refit_serving_pools) and rank_demand.cpp.

## Code Samples & Guidance

None; the withdrawn contract samples no longer apply.

## Files



## Validation

Card-free fixtures for steps 1-3 (CI). For a changed allocation only: one installed start per affected production layout and same-day mirrored pairs under short GPU leases.

## Effort & Risk

Refactor only after measured failure diagnosis. Host entry geometry is required for truthful shared-mode retention; unsupported tier combinations refuse, not approximate. Verify actual production reachability before deleting old arithmetic.

## Standards



## Acceptance Criteria

The limiting rank and its usable margin are reported from complete costs; reported capacity never exceeds physically backed pages; no reproducible decode, prefill or first-token slowdown in same-day pairs for any layout whose allocation changed; no hand-picked reserve or model budget.

## Notes

Second review RSC16 second design review, code guide H: reuse validated rad0029/VTP33 own-split; common rad0011 refit refuses before that path. Instrument exact archived input and matched long profile, selected calibration (seed entries FlashNext only) and complete rank facts. Refactor existing solver before final admission; verify every rank before and after carve, no duplicate writer. Separate managed patch responsibilities, dependency/anchor/composition and legacy tests.

Consolidated cleanup ownership: I1 native allocation/geometry, I2 retained host sizing, I3 calibration and contract migration. RSC12 cache owner in progress; RSC15 remains deferred. No separate plan.

Fourth review (RSC16 guide J): exact target production source identity mandatory; reviewed materialization experimental. Use checked group block vector and carve reservation sequence, not paged_split scalar; preserve native host cap with floor(slot count), separate checkpoint want/floor/actual. Single-engine fixed-backed initial scope includes Qwen hybrid declared state/window groups. Lease for planning that allocates; no power writes.

2.3 review guide K1-K4/K6: exact upstream and 34 materialized patch hashes checked. Native named-card reserve/spare, window/ring and checkpoint-draft-window policy reused. rad0011 still precedes rad0029; scalar inverse/floor bug remains. plan_done occurs AFTER pools.configure. No duplicate solver, kernels or allocator. Do not start until final merged identity is rechecked; retain fixed-backed discrete hybrid state/window scope and fail closed unsupported combinations.

Readiness review guide L1-L3/L5: explicit fixed-backed discrete dense text scope (ordinary bounded windows and linear/conv state included; runtime reference-ring, generators, streaming, expert/fleet/lending/unified/explicit cap unsupported initially). Native config/inspector and owner reader migrate together. Shared auto bounded by existing service ceiling; numeric packed minimum >= L; legacy untouched. Per-rank receipt currently omits queue scratch/prefetch and uses raw free, not usable room; reuse native ledger and distinguish limiting margin. Version actual shared EnginePlan/managed producer-consumer chain, keep historical readers. Proposal/live gate before first pool, allocated and carved receipts and front readiness distinct. See guide L for exact code anchors and tests.

RV4754: do not start full shared-mode allocation/retention schema migration until exact baseline 2.3 accepted. During bump preserve existing measured rank-local geometry, actual carve/ready, reserve and refit failure evidence; if legacy regression proven, implement minimal shared native extraction compatible with current contract and retain it for this plan.

First step (about a day, no allocation or hot-path change): step 1. Order across the KV items: RSC17 step 1, step 2, then RSC18 tests, then RSC17 step 3 only if reproduced.

2026-11-29 step 1 implemented: rad0011's rank record counts queue scratch and the expert prefetch ring (and unified host pool) in required/fixed; the start-up log reports each rank's usable memory and margin under the native reserve rules, and names the limiting rank (docs/evidence/2026-11-29-rsc17-rank-ledger). claimable_bytes stays raw free (stored-plan equality). Card-free: 374 stored measurements stay admissible; least free less complete required 110.9 MiB. A stored Flash-Next start had 0.7 MiB usable beyond its reserve, not the 290.8 MiB its record implied. No capacity gain and no allocation change. Not yet seen from a live start.

2026-11-29 step 2 measured on the real KVManager (docs/evidence/2026-11-29-rsc17-page-arithmetic). Block allocation and per-session counting are exact. Inexact: the aggregate token figure exceeds blocks x b by under one block (27B up to 15, Flash-Next up to 3), and pool_mib_for_tokens can be one block short for a target not a multiple of b; no shipped max-model-len is one. A user-set length that is not could be one block short; the scheduler then refuses the longest prompts at the exact limit. Do not make the inverse round up for the per-rank split: the limiting rank could not reach its own token figure and the split would turn off. No patch yet; lead decides among the evidence README's options.

2026-11-29 STEP 2 CLOSED without a patch (lead decision): no shipped layout loses or misallocates a block (token figure above blocks x b by at most 15 on 27B, 3 on Flash-Next; inverse short on 5490-68776 of the non-multiple targets 1..300000 per geometry, never on multiples; every shipped max-model-len is a multiple of 256). Known limitation: a user-set max-model-len that is not a block multiple can leave a one-session pool one block short, refusing only the longest prompts at the exact limit. The inverse must not round up for the per-rank split: its target is the limiting rank's own token figure, so that rank could not reach it and the split would turn off.

2026-11-29 STEP 3 reproduced, not yet changed (docs/evidence/2026-11-29-rsc17-startup-refusal): a 27B TP3 bf16_i8 start at 524288 tokens was refused because the shared pool (12431 MiB) is 0.940 of the dearest rank's one session (13223 MiB), while that rank's own split could take 23217 MiB. Per-rank figures are reconstructed from a served 262144 start of the same configuration. The same shared minimum is checked in the stored and live admission checks, so a fix is more than a reorder. No shipped layout is refused.

2026-11-29 STEP 3 DEFERRED, OPEN (lead decision; the lead is putting the choice to the user). Trigger: implement when a 512K-class session length is wanted as a supported layout. Fixture: docs/evidence/2026-11-29-rsc17-startup-refusal (check.py). At 524288 tokens rank 2 needs 13223 MiB for one session, the shared split gives 12431 MiB, its own split could take 23217 MiB; ranks 0 and 1 need 7199 of 12196 MiB. A fix must judge each rank's own pool against that rank's own need in rad0011's refit and in both the stored and live admission checks (components/serving/v2/admission.cpp, which compare the shared kv_resolved); the recorded plan carries only shared figures today. Pairs only if a shipped allocation changes. Today only an experimental 524288 layout hits it.

2026-11-29 STEP 3 REOPENED by the owner (very large sessions) and implemented (docs/evidence/2026-11-29-rsc17-large-sessions). No amount of KV is required to start: rad0011's refit and both admission checks keep only the physical refusals (statics, expert floor, staging), and one session or the calibrated backing fraction stays what the KV share is raised toward. KV bytes per token are rounded up, so max-model-len no longer has to divide one session's KV (fixed per-sequence state). rad0074 (experiment session-beyond-pool until promoted) reports the KV capacity per rank and the most one session can hold, repeated by bc-serve. Live on qwen27b-tp3 fp8: max-model-len 1048576, 1400000 and 2097152 start; capacity 1,428,496 / 1,422,288 / 1,407,536 tokens; a prompt over the pool gets HTTP 400 context_length_exceeded naming the figure. Shipped allocations unchanged (card-free old/new refit comparison). A max value for max-model-len is not built: not a small change. Open: a session near the pool's full size has not been run (515,407 tokens completed); quality past 262,144 positions not measured.

2026-11-29 installed three-card TP3 start on bc-radiance 2030.10.0 (rad0074 in production), qwen27b-tp3-long-q8: bc-serve reported 942,016 tokens on each of three ranks and 3.59 sessions of 262,144; lines kept in docs/evidence/2026-11-29-rsc17-large-sessions.

Closed 2026-11-29. The installed 2030.10.0 three-card start reports each rank's complete ledger and the limiting rank (rank 2, usable margin 98.23 MiB) and carves 942,016 tokens, 58,876 blocks of 16, matching the reported capacity (#1844). No shipped allocation changed by steps 1-3 (card-free comparison in docs/evidence/2026-11-29-rsc17-large-sessions), so no slowdown pairs were required. Kept as stated: the step 2 block-multiple limitation; not tested: one session near the full pool, quality beyond 262,144 tokens, Flash-Next with a very large session limit.

## Change Log

- 2026-11-27T03:42:00.914197+00:00 (created-by): Created by agent
- 2026-11-27T03:47:49.501797+00:00 (updated-by): Updated: section:notes, section:steps
- 2026-11-27T03:48:39.685143+00:00 (updated-by): Updated: section:notes
- 2026-11-27T04:00:44.567682+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:effort_risk, section:notes
- 2026-11-27T04:01:17.824450+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-11-27T04:18:31.945889+00:00 (updated-by): Updated: section:notes, section:validation, section:acceptance_criteria
- 2026-11-27T07:13:13.774456+00:00 (updated-by): Updated: section:steps, section:notes
- 2026-11-27T07:29:21.650576+00:00 (updated-by): Updated: section:notes, section:validation
- 2026-11-27T07:30:28.167324+00:00 (updated-by): Updated: section:notes
- 2026-11-27T15:12:42.204283+00:00 (updated-by): Updated: section:notes

## Notes Append

2026-11-28 narrowed after the 2.3 re-evaluation (see RSC16). Remaining slices, startup-only, low runtime risk: (1) exact rank ledger: rad0011 plan-memory, the native vram_budget seam, serving/rank_demand.cpp (unequal ranks, reserves, scratch, prefetch, held-out bytes, MiB boundaries); (2) shared startup capacity: fix the ordering where Engine::plan resolves the common split and rad0011's refit can refuse before rad0029 applies the better own split; an exact integer per-group page vector instead of the scalar inverse in KVManager::pool_mib_for_tokens/paged_split (a 65-token full-attention target needs 5 pages of 16, not 4); the native L/S/C option (omitted = legacy, auto = maximum safe packed capacity, numeric C = minimum) reusing vram_budget_resolve, no second solver; (3) versioned receipts: post-carve/backed/ready distinguished, replay of version-1 measurements, host-retention geometry migrated to TierExec slot layout or the shared-mode retention combination refused (TP3 profiles have zero host-KV, the first target). Each slice: component tests plus one live start; first investigation is the R9700 ledger, the only rank whose room raises shared capacity.
- 2026-11-28T12:55:27.574087+00:00 (updated-by): Updated: section:notes_append
- 2026-11-28T20:10:49.722797+00:00 (updated-by): Updated: section:title, section:description, section:steps, section:acceptance_criteria
- 2026-11-28T20:11:16.574705+00:00 (updated-by): Updated: section:detailed_solution, section:code_samples, section:validation, section:notes
- 2026-11-28T20:19:04.866885+00:00 (updated-by): Updated: section:notes
- 2026-11-28T20:58:34.251196+00:00 (updated-by): Updated: section:notes
- 2026-11-28T21:03:55.814726+00:00 (updated-by): Updated: section:notes
- 2026-11-28T21:05:34.792897+00:00 (updated-by): Updated: section:notes
- 2026-11-28T22:15:52.157289+00:00 (updated-by): Updated: section:notes
- 2026-11-29T01:25:11.388095+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:39:11.555616+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:39:16.538744+00:00 (state-transition): State: pending → completed
