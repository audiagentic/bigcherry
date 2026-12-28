---
id: RHP11
order: 10
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-10-31T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P3
work: L
---

# Live expert migration: epoch safety, residency and supported-layout qualification

## Description

**Merged into [RUM57](../../active/patching-radiance-upstream/RUM57.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

One owner for delivered helper-to-helper live migration and remaining safety/eligibility work (absorbs RHP06, RHP20 mechanics and RHP03 generation/snapshot recovery). Existing coordinator, journal, admission ledger, slot lifecycle and immutable owner maps remain authoritative; no rebuild of v23 or slice G. Engine-local ownership remains fixed. RHP09 owns policy/calibration, RHP12 independent acceptance, RHP15 media admission. Owner hold remains until explicitly resumed.

## Steps

1. Reuse existing worker_epoch/residency, coordinator and admission tests; reconcile actual remaining gaps against the archived RHP06/20 contracts. 2. Finish exact per-layout/format eligibility, owner-map and lifetime fault cases; use current native forced-move harness. 3. Close coherent bounded generation/snapshot recovery and per-card observability gaps using existing status/journal. 4. With RHP12/RHP09 validate exact remaining legal moves, frozen vs mid-scoring quality, actual policy-rate latency and stress, without broad reruns. Owner hold and no unqualified automatic movement remain.

## Detailed Solution & Technical Design

Epoch state machine (one transaction at a time): ACTIVE(N) -> PROPOSED -> RESERVING -> COPYING -> PREPARED(N+1) (all uploads done, pointer tables ready, digests and ACKs from every engine rank, every helper and every residency manager) -> QUIESCING (hold new-step admission; let issued steps finish under N, including pre-queued lane waits, MTP draft/verify, CPU combine jobs and the engine's consumption of combined rows) -> COMMIT(N+1) (publish active epoch with the existing system-scope fences; all participants ACK) -> RETIRING(N) -> ACTIVE(N+1). One epoch per whole model step (all 48 MoE layers and MTP). Immutable double-buffered owner maps and helper pointer tables; the inactive buffer is prepared while N serves and never recycled until old GPU references retire. Combine jobs carry their epoch and participant set and never span a flip; combine.done is not a lifetime fence for the output plane - add an engine result-consumed acknowledgement. A small transaction journal (last committed generation, candidate digest, participant state) for crash recovery. Rollback is a new forward epoch, never a reused number or a restored bitmap.

Keep existing worker_epoch.h placement_candidate_valid and EngineRankCoordinator/worker_move_slots protocol; do not remove sealed local-vs-helper ownership check until RHP13 destination engine shards can reserve/materialise/publish all ranks. Reuse current generation/StepTicket/consumption proofs; never dereference skip-owned placeholders, protect BF16, keep old owner and pointer tables through quiescence, reserve physical overlap, precommit abort and postcommit forward recovery. Audit exact rad0002 hooks in common MoeQ/FP8 blocks, fused gather once-only reduction and rows eligibility; generic provider seam only if it removes anchors without hot-path overhead. Owner hold and existing failure gates unchanged.

RV4929: worker_epoch.h:628 still rejects engine-local ownership changes. worker_move_slots.h reserve charges all incoming slots while old slots are live; commit activates incoming and retires outgoing; reclaim requires reopened_exactly ACK, not an ACTIVE snapshot. Full-capacity exchange must fit temporary old+new bytes/slots including scratch; final-fit alone is insufficient. If no staging headroom, refuse the entire exchange, no speculative source eviction or partial map. Four-plane ready mask is current backend contract, not a general quant format count; RUM17 must establish actual planes before a new format is admitted. RHP13 must serialize native mover/recall and migration against the same generation and per-rank slot writer. Keep sealed local guard until its own explicit re-entry and tests.

## Code Samples & Guidance



## Files



## Validation

Card-free: structure sizes/offsets/alignment; dynamic helper and rank counts; one owner per eligible expert; digest agreement; invalid epoch/digest; lost or delayed ACK; duplicate commit; aborted staging; epoch monotonicity; concurrent propose/commit; failed helper before and after commit. With RHP06: forced-churn stress (>=1,000 transitions) and the stage 1 end-to-end gate (RHP12).

Card-free forced fault tests at reserve, per-rank readiness, quiesce, publish, commit/retire/reopen; prove TP all-rank exactness, invalid destination refusal and no stale pointer; RHP13 cross-owner remains deferred pending existing helper safety/quality gates.

RV4929: forced tests for zero spare slots (entire exchange refused, original owners and charge intact), one-slot staged cycle, multi-destination reserve failure after earlier reservation, missing final plane, late rank ACK, native recall during candidate, old-reader delayed past commit, postcommit reclaim refusal, duplicate/stale ACK and bounded stop/forward recovery. Poison retired slot and assert no stale/missing/duplicate work. Reuse existing coordinator, journal, ledger and consumption test harness; no alternate protocol.

## Effort & Risk

Depends on: RHP06. Added by the 2026-10-31 GPT review of this plan.

## Standards



## Acceptance Criteria

v23 is the only protocol; every transition passes the card-free suite; with RHP06 a live expert move under serving traffic completes with exact per-step ownership agreement and no missing, duplicate or stale-epoch expert work.

Transferred RHP06: verify immutable host weight source, reserved/copy/ready/active/retiring slots, protected experts, MTP and capacity, byte-identical planes/pointers, no stale references or leaks (poison retired slots), exact per-step generation and exactly-once consumption. Fault injection for copy/checksum/pressure, lost ACK, crash, timeout, delayed retirement, prequeued lanes, CPU combine, wrap, rollback or safe stop. >=1000 forced transitions across eligible same/cross-ISA pairs including zero-owner destination, near-capacity exchanges and 42K prefill; reuse compatible receipts. Same ISA bit identity; cross-ISA numerical gates. RHP12 retains strict idle and migration latency limits and measured failure.

Transferred RHP20: derive matrix of actual layouts x role x arch x format/budget from current configs and row providers; include 4gpu, 2xtx, rdna2-head/tail, TP2 engine and gfx1201 helper where applicable. Record supported/disabled/not-applicable with reason, per-card ownership, bytes, move outcomes, calibration key and receipts in LIVE_PLACEMENT. Destination eligibility before proposal plus authoritative receiver check; protected BF16 and native U4/E4M3 scales, no retired block-FP8 positive obligation. Verify rank-0 heat completeness and all-rank epoch/consumption for TP before enabling; never infer last helper is tail or enable unsupported layout. Engine/helper moves deferred RHP13.

Transferred RHP03: one coherent generation/status surface with GPU owner distinct from tier; bounded existing journal and optional compact versioned machine-local ownership snapshot (model/container, exact engine/plugin/patch, ordered BDF/slot geometry, coverage, owner digest, previous validated generation, timestamps/reason). Atomic fsync/rename/checksum; round-trip, partial/corrupt/stale/wrong identity/permission tests; static fallback or safe refusal. Never treat file as actual GPU residency or revive restart activation; validate loaded weights and all participants. No new database/polling/exporter or per-expert labels; RHP01 coverage and RHP09 decision metrics.

Card-free forced fault tests at reserve, per-rank readiness, quiesce, publish, commit/retire/reopen; prove TP all-rank exactness, invalid destination refusal and no stale pointer; RHP13 cross-owner remains deferred pending existing helper safety/quality gates.

## Notes

Plan source: GPT staged plan 2026-11-01 (gateway session ses_335f497feb31449a, request req_main_8f893e8abe79), reviewed against the code. Delivered together with RHP06 as one stage 1 milestone; neither is complete alone. Deterministic mode (--deterministic) keeps placement fixed.

PROGRESS 2026-11-02: spec merged (#508, docs/design/moe-remote-placement-epochs-v23.md, offsets compile-checked). Slice A merged (#513): v23 layout - canonical owner generations, PlacementControl, journal, ACKs, per-request epoch/slot, consumed stamps; old ownership-bitmap API removed; hardware identity vs main passed (24,571 owned experts, byte-identical single-stream text, step time within noise). Slice B (#515): CPU epoch controller (worker_epoch.h), helper slot ledger (worker_residency.h), peak-load heat policy with bounded swaps (worker_heat.h), card-free tests incl. exhaustive policy oracle. Next: slice C (engine step admission in the managed rad0002 patch) - research on step boundaries, MTP lifetime, graph replay and the last consumer of the result plane in progress (gateway request req_main_e70e447f5747).



PROGRESS 2026-11-03 slice C step 2 (branch feat/rhp11-slice-c-admission): per-step admission ledger with derived capacity (route banks + 1); per-rank device-memory consumption counts sealed to the host once per parent behind a radiance event; fail closed on an invalid seal; no-op placement epoch cycles through PlacementControl; helper drain via the burst word (lanes keep main's serving/waiting loops); drain-time lane identity published by the helper CPU at drain ACK. Hardware: identical text throughout; cycles complete (27-30 per cycling arm) with no hang. Performance history: the first correct form cost +2.6% 1-stream decode; rounds 1-6 reached +0.8-1.0%; hybrid builds (swapping only the helper binary) put the cost in the helper; a cumulative helper bisect (main engine; H0 main sources, H1 shm layout, H2 epoch coordinator, H3 lane loops, H4 completion stores: +0.14/+0.06/(stall)/+0.09/+0.62%) and bisect 3 (round 6 without the stores: +0.81% to +0.30%) isolated the two per-request system-scope stores of done_epoch/done_slot in lane_publish_done. Round 7 (71c6af599) restores main's completion kernel and moves those words to the drain ACK: 1-stream decode +0.14% (cycles off) / +0.28% (cycles on) vs main, within noise (runs/rhp11-c2-ab7). The intermittent +60% after-idle stall seen during this work also occurs on main, so it is not slice C's. Follow-ups: RHP15 (media encoder passes vs admission), RHP16 (calibrated move triggers).

PROGRESS 2026-11-03 slice D (PR #557, branch feat/rhp11-slice-d-engine-gpu): two owner-bitmap generations per engine rank, selected by the pass StepTicket; route-mark identity check once per request; exact per-parent consumption seal and r3_moe_all_ranks_consumed; full transaction driven by one production EngineRankCoordinator (engine RESERVED, per-rank upload/readiness, quiesce, commit, retire, bounded REOPENED); helper 0 seals the filtered bootstrap owner map once and engine rank setup waits for it; precommit faults abort forward with serving untouched; local-only admission when the patch policy declares no mailbox ops. Hardware path to parity: first form +1.5% 1-stream (per-route owner lookup) and every cycle aborted (no engine RESERVED, then an unsealed bootstrap digest -> INVALID_MAP, then the engine refusing the unsealed map at kernel declaration); four fix rounds plus two independent reviews. Final evidence on radiance 1.16 (runs/rhp11-d-ab5, ab6): decode step 1-stream -0.42% (off) / +0.08% (cycling), 6-stream -0.31% / -0.29%, prefill unchanged, text identical, 27-54 same-map epoch cycles per cycling arm with no fault; 6-stream MTP acceptance varies 0.56-0.64 per round in every arm and run (noise, not slice D). The handoff-disabled configuration cannot start Flash-Next on this layout (engine OOM without helpers), so B1's fix is covered card-free through the real patch policy. Next: slice E (helper GPU slot migration, worktree feat/rhp11-slice-e-helper-slots, in progress).

PROGRESS 2026-11-04 slice E (PR #558, branch feat/rhp11-slice-e-helper-slots): helper expert arena of fixed slots with the layout budget kept as an expert-weight budget (a part-2 attempt to count lane buffers inside it would have cost 573 experts on flashnext-4gpu and was reverted); extra buffers checked against hipMemGetInfo; Request::generation_slot moved to +36 so bank selection reads no new cache line; live helper-to-helper moves (local/helper split immutable), committed-budget CAPACITY refusal, per-expert private-stream uploads, READY after last event and bank, reclamation after REOPENED, CLEANED-gated proposals with deadlines. Two independent reviews (4 + 3 findings) fixed. Hardware on radiance 1.16 (runs/rhp11-e-ab1..ab4): decode within noise of main at 1 and 6 streams, prefill unchanged, text identical, 28-29 same-map cycles per cycling arm with no fault. No real move has run on a GPU yet: slice G (forced-move mode) is in progress on feat/rhp11-slice-g-forced-move, stacked on E.

2026-11-29 forced-move stress on flashnext-4gpu (lane build of #1855, stock power, `serve --lab-experiment` with rhp20/tail.experiment.json): 1002/1002 committed, 0 aborted, 0 in flight, 334 per helper pair, under 6x12x1024 decode (MTP 3) plus ten 44K prefills; owner exit 0. Limits: every swap was in layer 0 (8 distinct experts); no KL, per-expert identity, zero-owner or static-control arm; no live policy. Evidence: docs/evidence/2026-11-29-rhp11-forced-move-stress.

2026-11-29 step-time gate (RHP12; RHP06 limits) FAILED during migration, A B B A on the #1855 lane build (control: same lab plan, schedule paced so no swap issues): decode event gap p95 +31.1% (limit 5%), p50 +3.4% (limit 2%) while swaps landed at about 4/s; both within 0.4% in the repeats with no swaps. Engine ms/step +1.9% both during and after swaps, so not attributable. Lead disposition: item stays open, no limit change. Open question: whether the limits hold at the live policy's actual move rate, far below this forced rate; untested, not a pass. Card-free epoch/shm/forced-move/admission tests passed in the lane build and ran in #1855 CI. Evidence: docs/evidence/2026-11-29-rhp11-step-time-abba.

- 2026-11-30 on hold by owner decision (not completed). State: forced-move stress passed; the step-time gate FAILED while swapping (p95 client event gap +31.1% against a 5% limit, p50 +3.4% against 2%; docs/evidence has the runs, #1856, #1859). Remaining: meet the gate or measure the limits at the move rate the policy really produces, and the card-free protocol suite. Automatic moves stay off.

- 2026-11-30 recorded at the 2.3 closing: what live expert moves cost in speed, and whether replies change while they happen, is untested under the efficient power profile (now the base). The forced-move stress and the failed step-time gate ran at stock power and had no KL, per-expert identity or static-control arm. Nothing is to be built or measured for the bump; take these arms up with the remaining step-time work.

2026-11-30 RV4818 controlling scope absorbs RHP06 and RHP20 mechanics plus RHP03 generation/snapshot. Existing physical and protocol design historical, do not reimplement. Owner hold retained. RHP15 separate actual media bug, RHP13 deferred cross-tier expansion. RHP12 independent acceptance and RHP16 warmed-policy quality; no current pass claimed.

RV4918: RHP09 now owns cost/derive/adaptation; this item owns existing helper epoch/slot/consumption correctness exclusively. Forced helper tests under owner hold/explicit approval may establish RHP12 evidence; automatic policy remains off. worker_epoch.h:587 placement_candidate_valid rejects local-vs-helper changes; leave this until deferred RHP13 supplies all-rank materialisation/readiness. Existing EngineRankCoordinator and worker_move_slots::Participant are the extension points, not new epoch or pointer registry.

RV4924: forced helper migration tests include supported W4/FP8 first and IQ8R/IQ2 only after RUM17 capability. Geometry comes from container and native declarations; ensure all scale/weight planes and TP shards ready before commit, same generation/map/ticket and explicit rejection of incompatible destination. Common MoeQ handoff and epoch protocol retained, no model-specific coordinator. Current hold and local-vs-helper ownership prohibition unchanged until RHP13.

RV4929 review closes the design boundary only. RHP06/20 mechanics already transferred here; RHP12 latency and numerical failures and owner hold remain.

RUM19 owns migration from custom execution to native graph/provider. Existing ticket, epoch, reserve/ready/active/retiring/drain/rollback remain; use native handle readiness, layout/footprint and completion for all declared planes, not fixed four-plane helper contract. No new format-specific movement or duplicated native writer. Safety/quality holds unchanged; validate static native-helper before requalifying dynamic churn.

Helper-first sequencing: use sealed static ownership and native readiness/transport safety in RUM19 now; keep live moves disabled. Existing dynamic migration fault and latency resolution, all-plane moving reservation and churn follow static cutover, with existing owner holds. Do not gate static enablement on unrelated moving-policy implementation.

2026-12-15 parked: helper-to-helper live migration exists and is disabled in every shipped config; engine-to-helper migration is not implemented. No layout names a gain that needs it. Reopen with a measured case.

## Current evidence reconciliation (2026-11-10)

Historical notes saying no real move had run are stale: live migration shipped in PRs #542/#557/#558/#572 and paced 131-committed-move KLD is in RHP06. The broader RHP12 performance and per-layout acceptance remains open; do not rebuild slice G.

## Change Log

- 2026-11-01T22:51:14.829553+00:00 (updated-by): Updated: section:title, order=10, work='L', priority='P0', section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:50.943098+00:00 (updated-by): Updated: section:ledger-events
- chg_20261101_233905_design-spec-for-moving-experts_5737
- 2026-11-01T23:39:09.725180+00:00 (updated-by): Updated: section:ledger-events
- chg_20261102_002949_groundwork-for-moving-experts_1337
- 2026-11-02T00:29:56.603122+00:00 (updated-by): Updated: section:ledger-events
- chg_20261102_022722_groundwork-for-live-expert-pla_5619
- 2026-11-02T02:27:26.869346+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-02T02:40:47.403962+00:00 (updated-by): Updated: section:notes
- chg_20261102_024204_planning-records-updated-with_6210
- 2026-11-02T02:42:16.533832+00:00 (updated-by): Updated: section:ledger-events
- chg_20261102_055505_groundwork-for-live-expert-pla_6885
- 2026-11-02T05:55:09.623001+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-03T00:02:36.089233+00:00 (updated-by): Updated: section:notes
- chg_20261103_000523_the-engine-can-now-pause-drai_4810
- 2026-11-03T00:05:27.792971+00:00 (updated-by): Updated: section:ledger-events
- chg_20261103_190740_the-engine-side-of-live-expert_4409
- 2026-11-03T19:07:44.686043+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-03T19:08:17.653290+00:00 (updated-by): Updated: section:notes
- chg_20261104_005244_helpers-can-now-take-over-and_6656
- 2026-11-04T00:52:48.511888+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T00:52:52.689176+00:00 (updated-by): Updated: section:notes
- chg_20261104_065043_experts-can-now-be-moved-betwe_3090
- 2026-11-04T06:50:47.247787+00:00 (updated-by): Updated: section:ledger-events
- chg_20261104_150859_flash-next-can-now-move-hot-ex_3589
- 2026-11-04T15:09:07.352451+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-10T03:37:02.402821+00:00 (state-transition): State: pending → in_progress
- 2026-11-29T06:39:36.727551+00:00 (updated-by): Updated: section:notes
- 2026-11-29T07:27:56.647205+00:00 (updated-by): Updated: section:notes
- 2026-11-29T18:46:28.562095+00:00 (state-transition): State: in_progress → pending
- 2026-11-29T18:46:46.177215+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:21:59.828591+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4818
- 2026-11-30T01:56:43.586124+00:00 (updated-by): Updated: section:title, section:description
- 2026-11-30T01:56:58.317343+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:57:11.429562+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:57:24.503191+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:57:34.708302+00:00 (updated-by): Updated: section:steps
- 2026-11-30T02:00:06.685212+00:00 (updated-by): Updated: section:notes
- RV4906
- 2026-12-02T00:35:15.539638+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4918
- 2026-12-02T01:04:22.906538+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:11:13.226284+00:00 (updated-by): Updated: section:description, section:steps, section:acceptance_criteria
- RV4924
- 2026-12-02T02:10:23.041204+00:00 (updated-by): Updated: section:notes
- RV4929
- 2026-12-02T02:46:27.667874+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- 2026-12-02T05:07:49.757786+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:01:38.821392+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:48:57.916108+00:00 (updated-by): Updated: priority='P3', section:notes
- 2026-12-18T08:41:31.625985+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.411664+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:19.219493+00:00 (state-transition): State: pending → superseded
