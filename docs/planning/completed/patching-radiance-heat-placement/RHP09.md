---
id: RHP09
order: 20
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-10-31T00:00:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P3
work: L
---

# Hardware-aware expert placement: calibration, cost model and adaptive policy

## Description

**Merged into [RUM57](../../active/patching-radiance-upstream/RUM57.md) on 28 December 2026.** What is left, what is known and when to resume are there. This page keeps the full design and history.

Single owner for topology discovery, measured cost model, calibrated controls and adaptive placement (absorbs RHP16 and prior RCS10). Native admission and one calibration schema/store remain authoritative. RHP01 owns route observations, RHP11 transaction mechanics, RHP12 independent qualification, RHP13 deferred cross-owner actuation, RUM16 native serving consolidation. RSC27 first-start and REL01/02 carry gates remain independent; derive defaults, measure only unknowns, log overrides and reasons.

## Steps

1. Freeze exact source/ABI/recipe/model/layout/provider identities; reuse RHP01 credited coverage, native resource receipts, existing calibration store and RSC27 nonblocking start. 2. Card-free topology/link graph and cost replay, then measured device/format/row/phase service curves, PCIe shared-domain contention, actual available capacity and queue/drain costs. 3. Fit critical-path predictor and held-out error bounds; compare heat-only/static vs cost-aware. 4. Derive controls and effect gate from measured noise, drift, sample coverage, move bytes and observed transaction duration; no literals. 5. Shadow evaluate workload shifts; observe-only; controlled forced tests remain under RHP11/RHP12 and owner hold. 6. Qualify helper-only policy with frozen map and genuine mid-scoring moves, then default change only by owner approval. 7. Cross-owner proposals only after RHP13 re-entry; optional lane adaptation idle-only after independent bit parity.

## Detailed Solution & Technical Design

Extend existing topology/cost calibration, not new solver/store: measure per-format, row bucket, phase, device BDF and link contention domain; local VRAM/host streaming, remote compute + activation handoff + combine, demand staging, migration and queue/critical-path costs. Use existing RHP09 calibration identity and existing policy replay; estimate layer max/barrier and co-occurrence from bounded sampled route records, not summed expert time. Reserve capacity from native plan (RUM16-S); distinguish pinned host physical charge from logical weight bytes and migration overlap. Validate 2x gfx1100 engine + gfx1201/gfx1030 helpers against TP2 and R9700-engine controls; no fixed rank order or tail assumption.

Extend worker_policy_driver/derive/live/input/heat and replay rather than new policy. Compare existing heat-only vs phase/device/cost/capacity-aware shadow plans, using native HeatEngine observations and measured curves. Score expected critical-path savings over residency horizon less H2D/D2H/disk/epoch and opportunity costs, constrained by per-format eligibility, physical bytes including staging, per-layer service/queue and hysteresis, link budgets and uncertainty. Co-occurrence only if bounded route samples prove extra value. Keep native per-step fast local swaps; slow controller supplies envelopes and cross-owner proposals, no competing allocator or ranking loop. Preserve fail-closed calibration, deterministic mode, owner hold and RHP12.

RV4933: worker_heat.h:121 objective is static head-share/cold-tail heat fraction, not time; worker_policy_driver.h:251-279 assumes one stride and optimistic eligibility. Preserve derive/replay/whole-group transaction and receiver reserve authority. Use actual destination capability and stride. Score paired identical route/phase windows with shared-link, queue and max/barrier critical path; horizon gain = summed paired time deltas minus migration/epoch/loan/opportunity cost. Admit only conservative lower bound above measured paired noise; absolute 10/20% errors not sufficient. Deterministic ties, stale/invalid/dwell/cooldown refusal. Add bounded co-occurrence only on held-out incremental value. Native HeatEngine sole fast loop.

## Code Samples & Guidance

Driver::evaluate builds immutable inputs at fully reopened ACTIVE boundary, derives physical ledgers then heat::propose; extend existing candidate scoring, not parallel planner. derive::derive_policy_values is shared by calibration and adoption; extend measurement schema/version, reject stale/incomplete keys. Cost(candidate)=predicted layer critical path (overlap and shared links, not sum of expert times) + opportunity cost; admit only when conservative horizon gain exceeds copy/epoch cost plus uncertainty, all slot/format/coverage/budget gates pass. Native HeatEngine remains sole per-step local mover; slow policy publishes envelopes/ownership intents. Replay same native function, not Python approximation.

## Files

engines/radiance/components/moe-remote/{worker_policy_driver.h,worker_policy_input.h,worker_policy_live.h,worker_policy_derive.h,worker_policy_measure.h,worker_policy_calibration.h,worker_policy_effect.h,worker_policy_probe.h,worker_policy_replay.h,worker_heat.h}; corresponding *_test.cpp and worker_policy_replay_main.cpp. Existing serving calibration store, native core/place/heat.* and Engine::tiering_dispatch, RHP01 source, RUM16 plan receipts.

## Validation

Card-free: synthetic PCI graphs, missing device, shared uplink, budget overflow, cache keys. Hardware: link repeatability within 10% idle; calibration picks today's W4H2 + 32-row configuration for XTX decode unless measurement says otherwise; predictor within 10% p50 / 20% p95 of held-out 24-row decode and 2048-row prefill layer completions; last-helper prediction correct on >=80% of well-separated cases.

Held-out phase/row/topology prediction and uncertainty bounds; no move when unsupported or uncertainty exceeds gain. Record measured H2D/D2H contention with KV and TP traffic, actual bytes and critical path; leave automatic policy disabled until RHP12.

Card-free tests: each derivation from a recorded series of measurements (golden series from policy-live-5 to policy-live-8 evidence), re-derivation on a layout change, override printing, observe-only before calibration, deleted settings absent. Hardware, decode and prefill reported separately, on Flash-Next with the four-card layout: (a) the workload shift in both orders (filler then docs, docs then filler) with derived settings reaches the same end state as the experiment settings (filler TTFT 13.3 s, documentation prefill within 2% of its start, no aborts); (b) a transaction's step-time disturbance stays inside the measured noise floor; (c) a 2 h mixed soak: moves per hour bounded, no expert moved back within the derived residency, decode step time equal to policy off; (d) KLD and top-1 against BF16 within the gate. Every derived value is recorded with the run that produced it.

Replay held-out workloads and workload drift with static/heat-only controls; reject stale/low coverage, incompatible format or no demonstrated positive gain; report measured improvement and bytes/token, no new hard-coded budgets, no live cross-owner until RHP13 gate.

RV4933 extend r3_policy_replay and existing evaluator, not duplicate solver. Split calibration/held-out episodes and layouts; compare static, heat, cost and optional co-occurrence on identical routes. Report paired delta/sign error, decision regret vs feasible observed alternative, uncertainty coverage, false moves, bytes and solver cost. Refuse when benefit <= uncertainty. Preserve original prediction/cold/soak gates; no live adaptation approval.

## Effort & Risk

Depends on: RAD23. Added by the 2026-10-31 GPT review of this plan.

## Standards



## Acceptance Criteria

Cards, links and kernel costs are measured automatically on any supported layout; a known topology is a cache hit (<0.5 s); the predictor meets its held-out targets; no change to serving behaviour until RHP04 stage 3 uses it.

Transferred RHP07: measured per-tier expert-row compute/transfer/queue cost, actual usable capacity after trunk/KV/reserves and shared uplink contention, topology descriptor from discovered devices/links not fixed device rank. Retain held-out predictor, cache identity and lower-bound gain gates; native replay for invariants, measured traces for performance. Conditional CPU miss/host-cache and cross-tier actuation remain deferred RHP13; no separate allocator or simulator.

Transferred RCS10: audit actual model/flags/device/shape-derived lane capacity versus actual_rows, row crossover and kernel choice, MTP/prefill/ubatch/slots/queue, memory/KV/host-pool/checkpoint/ngram budgets via existing native admission. Native typed YAML overrides only for actual choice, explain derived/override/skip and redundant override check, no hand-coded models, no getenv knobs. Derive classes from max sequences x (1+draft depth) with capacity/overflow bounds, actual_rows published before sequence; 4-row in 24-row lane within ~3% of 4-row helper time; no extra armed queue/poll. Preserve RAD12 four-class no-go and prior promoted RT128 evidence; only change on measured opportunity. Deterministic seeded shape/route replay (heat when present), optional bounded seconds/hard-cap calibration using existing helper replay, no extra engine/server or mandatory blocking ordinary start. Exact model/container/build/arch/topology/provider/control evidence validity, reuse existing store and inspect/clear/record hit or fresh, second start cache hit <0.5s or explicit reason; stale/incompatible fail closed. Flash-Next matched lane A/B within noise or better, second unseen synthetic shape without hand config, output identity, no unqualified default change.

Retained original measurement: stable device identity/arch/backend/usable expert budget and PCIe path, measured link bandwidth and contention groups, concurrent size sweep 4KiB-21MiB (one card, two XTX, XTX+engine, tail+XTX, BAR push+GPU read where relevant and safe); p50/p95; reuse HL02 and real helper stage act/GEMM/write/queue/wake. Separate GPU-event and host-observed timing, piecewise serial + max rank critical path, no cross-clock subtraction. Default-on bounded calibration with opt-out per owner, defer if resources unavailable, no blocking ordinary RSC27 start. Held-out original p50 10%/p95 20% and last-helper >=80%, repeatability and cache budgets unchanged; preserve declared role/memory/capability constraints.

Held-out phase/row/topology prediction and uncertainty bounds; no move when unsupported or uncertainty exceeds gain. Record measured H2D/D2H contention with KV and TP traffic, actual bytes and critical path; leave automatic policy disabled until RHP12.

The policy starts with no hand-picked policy number: every trigger, size and age is derived from a measurement recorded in a per-layout calibration store or is an explicit operator override that is printed; before calibration it observes only; the experiment-value runs are reproduced by derived values within the validation bounds.

Transferred RHP07/21: one native worker policy, observation-based heat half-life with separate decode/prefill weighting and bounded per-session contribution where needed; derive age/cadence, hysteresis, residency, move/byte caps and cooldown from measured data. Distinguish heat drift (re-solve), shape drift (retune), topology drift (recalibrate), residual drift (invalidate prediction); only commit when predicted savings lower bound beats movement cost and uncertainty. Native replay alternating shifts and multi-hour trace without oscillation; no independent Python planner. Compare first cold 27K after documents, settling and steady TTFT, doc throughput/decode both orders. Improve first-cold measurably or demonstrate transaction-time lower bound; no quality/effect/steady throughput regression.

Transferred RHP20/03: actual supported per-layout policy/calibration keys, per-card state/reasons, bounded decision/rollback/gain/churn telemetry using existing status; no duplicate collector or metrics namespace. Report calibrated/observing/off/degraded accurately; no silent enablement. RHP11 owns generation/eligibility, RHP09 measured costs, RHP12 independent gates. RSC27 owns first-run normal-start wiring (separate REL01 requirement); no duplication or new store. RHP22 four-GPU p99 FAIL remains, require warmed frozen final map and genuine mid-scoring moves under RAD08 methodology.

Transferred RCS10 optional online lane/crossover adaptation: existing observed actual_rows distribution may propose different derived classes only after RHP09 calibration/identity and bitwise tests; explicit enablement, idle point only, no mid-request or active lane change, bounded hysteresis/cooldown and fixed change budget, logs and rollback; no additional polling or armed queue. RSC27 ordinary start live traffic remains independently required; no new mandatory autotuning.

Replay held-out workloads and workload drift with static/heat-only controls; reject stale/low coverage, incompatible format or no demonstrated positive gain; report measured improvement and bytes/token, no new hard-coded budgets, no live cross-owner until RHP13 gate.

## Notes

Supersedes RPL01 (patching-runtime-placement). Budgets: cache hit <0.5 s, changed link 3-8 s, new GPU/kernel 5-15 s, cold first start 10-30 s cap. Plan source: GPT staged plan 2026-11-01.

2026-11-22 final BCOP authority reconciliation (BCOP118 BCOP30 BCOP32 BCOP33): RPL01's Phase-B additive placement score is invalid under overlapping compute/copy/wait. RHP09 remains the one Radiance topology and calibration authority: physical link identity, current ABI, measured engine/helper critical-path completion and real available VRAM, held-out predictions, cross-clock and no-P2P refusal. Consume existing QFP46/producer traces where applicable, never synthesize missing counters or build another generic runtime placement scorer; RHP04 owns actuation. Original source and reviewed decisions: docs/evidence/2026-11-22-bcop-final-disposition/README.md

2026-11-29, from superseded RHP04: the remaining measured cost-model work (apply a move only when the predicted gain's lower bound is above zero, and measured gain exceeds paired noise) belongs here; regression gates stay in RHP12 and allocator consolidation in RHP13.

2026-11-30 RV4821: RHP07 topology/tier costs transfer here; RHP16 controls and RHP13 deferred cross-tier actuation. RSC27 owns ordinary first-start calibration; RCS10 tune reuse. No pre-start GPU run forced by this consolidation.

2026-11-30 RV4862: measured per-layer link/consumer cost for RAD49 residual belongs here, reuse ENG01 actual wait/compute/transport and current histogram telemetry; RHP16 owns policy effect and RAD23 sole reduction choice, no second calibration store. RHP13 deferred.

2026-11-30 RV4889: RCS10 superseded here; original three layers and RAD12/RAD14 requirements retained in archive. Native admission authoritative, RSC27 live-traffic first start remains separate (auto_calibrate/ingest caller still absent in inspected source); RHP16 owns optional idle-only hysteresis/change-budget adaptation. No new cache, tuning framework or release prerequisite. Preserve prior P0 priority.

Original scope before consolidation (historical):


Owns measurement and cost-model validity for every layout; RCS10 owns default-on start-up integration and the tune cache, on one shared calibration schema and implementation. Discovery: stable logical device identity, architecture, usable expert budget after explicit reserves, eligible backends (engines/radiance/archs.toml), PCIe path, negotiated and measured link bandwidth, contention groups (extend tools/lab/radiance/host-link-bw.hip with concurrent and size-sweep measurements: one card, two XTX together, XTX + engine, tail + XTX, CPU BAR pushes + GPU reads; 4 KiB-21 MiB; p50/p95). Calibration per device, kernel variant and row/route bucket from replayed requests (replay-kernel-time.sh, --replay-sweep), helper stage times (act, gemm, write, queue/wake), separately GPU event time and host-observed completion. Cost model: piecewise, interpretable, layer completion = serial part + max over engine and helpers, built from engine-side timestamps (never cross-clock subtraction). Calibration on by default with an opt-out (owner decision 2026-11-01); it defers GPU work while another holder has the agent-lease gpu lease. Layouts keep declared constraints (roles or role preferences, inclusion/exclusion, memory caps, capability requirements); performance policy (head/tail shares, fixed ratios) becomes derived.

### Original Steps

1. Reconfirm exact current Radiance source/ABI, recipe and RUM migration state; the 1.14.0/protocol-v19 references in historical notes are not the calibration target. Bind discovery to stable physical device identity and current native owner/resource admission receipts.
2. Write the protocol, experiment or collector against current source; preserve one shared calibration schema/store and existing run-record integration. Card-free tests precede any GPU measurement, which requires the exclusive gpu lease.

RV4913/RV4914: absorbs RHP16. All validation and acceptance transferred verbatim; historical evidence, original derivation table, implemented slices and ledger remain in archived RHP16. References to RHP16 in imported historical criteria resolve here. RSC27 and owner hold unchanged.

RHP16 original steps 1–6 and 14-setting derivation table are historical implementation receipts; continue only remaining gaps after source audit. Preserve explicit operator override, observe-only for missing calibration, remove redundant settings only with consumer migration, and test no cross-loop ping-pong.

RV4923: calibration identity includes actual checkpoint hash, expert encoding/layout and model geometry, provider/row/phase, physical BDF/link, resource/ownership generation; reuse one existing store and derive only required unknowns. Compare Qwen35 IQ8R local/constrained with FP8 control, Flash-Next existing layouts, DeepSeek admitted text/disk Engram only. Model-independent cost units, per-model sample coverage, lookup/TP traffic and physical slot costs. No use of published TP4 heat/speed as calibrated BC evidence; no assumed fourth-card benefit. RUM17 gates eligible formats; unsupported owner excluded before scoring.

Use shared native execution/provider receipts from RUM19 for model-role capability and cost identity; obsolete format/row mappings or stale calibrations invalidate on engine upgrade. Offline replay independent; live adaptive promotion after RUM19 and RHP11/12. No helper-specific computation optimisation inside solver.

Helper-first: offline replay may continue independently without delaying RUM19/RUM17; calibrated live policy and adaptive placement later after native static cutover and RHP11/12 approval. No migration policy work in helper compute PRs.

2026-12-15 parked: live adaptive policy is off in every shipped layout (disabled_by_request), live moves are disabled, and this week's findings (helper time is weight reads, the handoff cost per layer is fixed, more engine experts and tp3 do not help) leave no harness-measurable gain for a placement cost model beyond the static engine-first rule (RUM36). Calibration records stay as shipped (calibration-kinds). Reopen only with a layout where heat-driven placement is measured to matter.

## Change Log

- 2026-11-01T22:51:30.189099+00:00 (updated-by): Updated: section:title, order=20, section:description, section:validation, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:47.166041+00:00 (updated-by): Updated: section:ledger-events

## Reviews

- RV4242
- 2026-11-20T02:32:00.345179+00:00 (updated-by): Updated: section:steps
- 2026-11-22T06:45:58.779822+00:00 (updated-by): Updated: section:notes
- 2026-11-29T00:57:44.012397+00:00 (updated-by): Updated: section:notes
- RV4821
- 2026-11-30T01:58:00.050511+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:00:31.667403+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:51:13.488341+00:00 (updated-by): Updated: section:notes
- RV4889
- 2026-11-30T04:57:48.699705+00:00 (updated-by): Updated: section:title, section:description, priority='P0'
- 2026-11-30T04:57:56.427316+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T04:58:04.402399+00:00 (updated-by): Updated: section:notes
- 2026-11-30T05:03:42.276615+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T05:04:18.952833+00:00 (updated-by): Updated: section:notes
- RV4905
- 2026-12-02T00:34:58.585884+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4913
- 2026-12-02T01:00:05.262546+00:00 (updated-by): Updated: section:validation, section:acceptance_criteria
- 2026-12-02T01:00:23.438148+00:00 (updated-by): Updated: section:detailed_solution, section:notes
- 2026-12-02T01:00:42.870812+00:00 (updated-by): Updated: section:title, section:description, section:steps
- 2026-12-02T01:01:01.620795+00:00 (updated-by): Updated: section:files, section:code_samples, section:notes
- 2026-12-02T01:03:49.969232+00:00 (updated-by): Updated: section:detailed_solution, section:steps, work='L'
- RV4923
- 2026-12-02T02:10:14.692020+00:00 (updated-by): Updated: section:notes
- RV4933
- 2026-12-02T02:48:47.544152+00:00 (updated-by): Updated: section:detailed_solution
- 2026-12-02T02:48:55.734646+00:00 (updated-by): Updated: section:validation
- 2026-12-02T05:08:05.136792+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:01:56.216286+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:48:52.552374+00:00 (updated-by): Updated: priority='P3', section:notes
- 2026-12-18T08:41:26.219197+00:00 (state-transition): State: pending → deferred
- 2026-12-28T03:24:15.281707+00:00 (state-transition): State: deferred → pending
- 2026-12-28T05:59:19.123399+00:00 (state-transition): State: pending → superseded
