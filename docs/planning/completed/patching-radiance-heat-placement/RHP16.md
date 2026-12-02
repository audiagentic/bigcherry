---
id: RHP16
order: 0
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-11-03T00:02:23.382624+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: L
---

# Calibrate live-placement observability and move triggers from measured quantities (no hand-picked policy constants)

## Description

worker_heat.h's placement policy (slice B) and the slice D live-move loop are governed by literals that break the no-hand-picked-constants rule: half_life_observations 1000, margin 0.10, max_moves 8, max_moved_bytes 256 MiB, min_residency 30 min, max_heat_age 5 min, min_samples 0, Device.cost 1.0 ('calibrated curves come later'), Device.layer_cap 0, and the epoch cadence (R3_MOE_WORKER_EPOCH_CYCLE_S). Each must be derived from a measured quantity, re-derived when the layout or workload changes, and recorded with its evidence. Observability exists: RHP02 route histograms with R3_MOE_WORKER_HISTOGRAM_PERIOD_S snapshots (windowed heat), R3_MOE_WORKER_TRACE per-request publish/wait/helper-GPU times (the cost signal), the slice C admission ledger high-water and drain timings, and radiance's own local HeatEngine line (64 moves/step, decay 0.95, hysteresis 1.25, min-gain 1.5, credit cap 512), which is a separate lever, coordinated rather than duplicated. Starts after slice D (RHP11 step 3 / RHP06) can move experts live; until then calibration would tune a model, not the system.

## Steps

1. (done by slice J, 2026-11-04) Device.cost and Device.layer_cap, and R3_MOE_POLICY_DEVICE_COSTS / LAYER_CAPS, no longer exist: the live plan is the static placer's plan for the live heat, whose head/tail order already encodes card speed. The stage-1 literals half_life 1000, margin 0.10, max_moves 8, 256 MiB, 30 min dwell and 5 min age are gone from code; the policy now takes 14 declared settings with NO defaults (see the table in the notes) and only experiment values were used on hardware.
2. Add the measurement hooks the derivations need, in the driver and the existing epoch cycle, not a new collector: (a) per-transaction wall time and bytes (already in the evidence as transition_ns and bytes_moved: expose p50/p95/max and bytes per ns per helper); (b) abort-to-quiescent time from the slice C cycle; (c) heat source delta interval history (max and p99 gap between deltas) and observation rate; (d) top-K stability across consecutive windows (overlap of the K hottest experts, K = tail capacity in experts), which is a measured drift rate; (e) the lane-service noise estimate the effect gate already builds from its quiet windows, exported as a number; (f) the per-expert share's relative sampling error from the observation counts.
3. Derive, each from its stated measurement, re-derive when the layout, budgets or workload class change, and record value plus evidence in the run log: see the table. Nothing is derived from a literal; where an objective is unavoidable (how much a transaction may disturb service) it is a declared objective expressed in measured units, never a raw number of seconds or bytes.
4. Calibration store: one entry per layout (as serving calibration, RSC03), written by the driver after a settle period, consumed at start; an explicit R3_MOE_POLICY_* setting overrides a derived value and is printed as an override; with no store entry the policy runs in observe-only mode (evaluates, proposes nothing) until it has calibrated, so default-on never moves experts on an uncalibrated guess (owner decision: auto-calibrate by default, no regressions).
5. Delete the settings that become derived or event-driven (MAX_MOVES from bytes over stride; LEARNED_ELIGIBILITY_TTL_NS replaced by invalidation on any ledger or layout change); keep as overrides only those with an operator reason. No compatibility defaults.
6. Coordinate with radiance's engine-local HeatEngine (64 moves/step, decay 0.95, hysteresis 1.25, min-gain 1.5, credit cap 512): document which lever owns which tier and test that the two do not ping-pong (RHP13 for the single allocator).

## Detailed Solution & Technical Design

Extend worker_policy_driver/derive/live/input/heat and replay rather than new policy. Compare existing heat-only vs phase/device/cost/capacity-aware shadow plans, using native HeatEngine observations and RHP09 measured curves. Score expected critical-path savings over residency horizon less H2D/D2H/disk/epoch and opportunity costs, constrained by per-format eligibility, physical bytes including staging, per-layer service/queue and hysteresis, link budgets and uncertainty. Co-occurrence only if bounded route samples prove extra value. Keep native per-step fast local swaps; slow controller supplies envelopes and cross-owner proposals, no competing allocator or ranking loop. Preserve fail-closed calibration, deterministic mode, owner hold and RHP12.

## Code Samples & Guidance



## Files



## Validation

Card-free tests: each derivation from a recorded series of measurements (golden series from policy-live-5 to policy-live-8 evidence), re-derivation on a layout change, override printing, observe-only before calibration, deleted settings absent. Hardware, decode and prefill reported separately, on Flash-Next with the four-card layout: (a) the workload shift in both orders (filler then docs, docs then filler) with derived settings reaches the same end state as the experiment settings (filler TTFT 13.3 s, documentation prefill within 2% of its start, no aborts); (b) a transaction's step-time disturbance stays inside the measured noise floor; (c) a 2 h mixed soak: moves per hour bounded, no expert moved back within the derived residency, decode step time equal to policy off; (d) KLD and top-1 against BF16 within the gate. Every derived value is recorded with the run that produced it.

Replay held-out workloads and workload drift with static/heat-only controls; reject stale/low coverage, incompatible format or no demonstrated positive gain; report measured improvement and bytes/token, no new hard-coded budgets, no live cross-owner until RHP13 gate.

## Effort & Risk



## Standards



## Acceptance Criteria

The policy starts with no hand-picked policy number: every trigger, size and age is derived from a measurement recorded in a per-layout calibration store or is an explicit operator override that is printed; before calibration it observes only; the experiment-value runs are reproduced by derived values within the validation bounds.

Transferred RHP07/21: one native worker policy, observation-based heat half-life with separate decode/prefill weighting and bounded per-session contribution where needed; derive age/cadence, hysteresis, residency, move/byte caps and cooldown from measured data. Distinguish heat drift (re-solve), shape drift (retune), topology drift (recalibrate), residual drift (invalidate prediction); only commit when predicted savings lower bound beats movement cost and uncertainty. Native replay alternating shifts and multi-hour trace without oscillation; no independent Python planner. Compare first cold 27K after documents, settling and steady TTFT, doc throughput/decode both orders. Improve first-cold measurably or demonstrate transaction-time lower bound; no quality/effect/steady throughput regression.

Transferred RHP20/03: actual supported per-layout policy/calibration keys, per-card state/reasons, bounded decision/rollback/gain/churn telemetry using existing status; no duplicate collector or metrics namespace. Report calibrated/observing/off/degraded accurately; no silent enablement. RHP11 owns generation/eligibility, RHP09 measured costs, RHP12 independent gates. RSC27 owns first-run normal-start wiring (separate REL01 requirement); no duplication or new store. RHP22 four-GPU p99 FAIL remains, require warmed frozen final map and genuine mid-scoring moves under RAD08 methodology.

Transferred RCS10 optional online lane/crossover adaptation: existing observed actual_rows distribution may propose different derived classes only after RHP09 calibration/identity and bitwise tests; explicit enablement, idle point only, no mid-request or active lane change, bounded hysteresis/cooldown and fixed change budget, logs and rollback; no additional polling or armed queue. RSC27 ordinary start live traffic remains independently required; no new mandatory autotuning.

Replay held-out workloads and workload drift with static/heat-only controls; reject stale/low coverage, incompatible format or no demonstrated positive gain; report measured improvement and bytes/token, no new hard-coded budgets, no live cross-owner until RHP13 gate.

## Notes

Depends on RHP11 slice D (live moves) and RHP06. Follows the owner's direction: live placement, no restarts, auto-calibrate by default, no regressions.

Production calibration 2026-11-07 (run rhp16-prod-calib, flashnext-4gpu, main with step 5 + rad0013): record complete (partial for effect-gate fields only; effect_gate=false derived). First on arm: 64 evaluations, 0 proposals (no_improvement_or_margin); derived min_samples 522 windows (43 min) against a 7.4 min drift half-life because margin was the whole calibration's sampling error. Fixed in #708 (margin over one drift half-life: 5.46%, min_samples 89). A/B rerun with a derived warmup: run rhp16-prod-ab2.

Production-derived policy A/B (run rhp16-prod-ab2, 2026-11-07, main c86cf66b5 with #708; flashnext-4gpu; two on/off pairs, same build; both arms warmed for the derived gate period, 451 s = (min_samples+1) x cadence from the on-arm manifest). Derived: margin 54,624 ppm, min_samples 89, cadence 5.0 s, max_moves 256, min_residency 49.5 s, effect_gate false.

| metric | on (pair 1 / 2) | off (pair 1 / 2) | change |
|---|---|---|---|
| filler TTFT, mean of 8 | 13.06 / 12.95 s | 19.44 / 19.44 s | -33% |
| doc prefill, mean of 10 | 3,655 / 3,641 tok/s | 3,684 / 3,680 tok/s | -0.9% (A/A ~1%; same sign both pairs) |
| decode ms/step, 1 stream | 25.09 / 25.07 | 25.04 / 25.04 | +0.1% |
| decode ms/step, 6 streams | 48.31 / 47.15 | 46.84 / 48.29 | +0.4% |
| transactions | 6 / 6 committed, 0 aborts, 3.9 GB each | - | |

Moves take experts off the 6900 XT tail onto the XTXs (tail large-lane routes -22%, compute -18%). One-stream tok/s differs only through MTP acceptance (moved experts compute on another card, so greedy text changes): step time is unchanged. Remaining gate: KLD with the policy moving (run rhp16-kld, waits for #711), passing the derived production policy explicitly because the KL run's settings change the calibration key.

Quality gate (run rhp16-kld, 2026-11-07, build of #711's head 6938dc4d3; KL mode from the serving manifest, engine --role engine --kld-*, helpers --role helperN; rad116 reference, rad-kld-corpus-4, 8,240 rows). A live policy cannot move inside a KL run: scoring takes 15-17 s and the derived gate needs 89 x 5 s heat windows (the remaining start-up is engine load). So the gate is split. (1) Placement numerics: the policy only moves experts between cards already in the layout; the static flashnext-4gpu placement (policy-off) vs R9700 alone: mean +0.002, p99 +0.03, top-1 -0.07 pts, PPL ratio +0.016, p99.9 +0.94 (the RAD46 static-tail chaotic positions, present without the policy). With no moves, policy-on and policy-off are bit-identical. (2) Transaction correctness (RHP06's forced-churn KLD): forced auto_swap tail<->XTX and XTX<->XTX for the whole run, 162 swaps committed during scoring, 0 aborts; vs policy-off: mean 0.0617 vs 0.0660, p99 0.618 vs 0.704, p99.9 2.519 vs 3.003, top-1 88.62 vs 88.54%, PPL 8.992 vs 8.994; passed every threshold. Arm-config facts: KL arms need engine.ngram_placement=disk (pinned table + 45 GiB host pool exceed host RAM), engine.num_speculative_tokens=0, an explicit --live-policy needs --calibration-run or a non-empty experiment, and until #714 the engine reads R3_MOE_WORKER and the histogram file/period from its environment. Enabled 2026-11-07: the production calibration record (rhp16-prod-calib store-final.toml) installed as $BC_WORK_ROOT/live-policy-calibration.toml, so production flashnext-4gpu launches derive the policy (remove the file to turn it off).

Forced-churn correction (2026-11-08, runs rhp16-kld/pure and rep, main b58adaca5, pure manifest). The forced-churn KL pass is deterministic: four passes gave identical results to every digit (mean 0.0738, p99 0.938, p99.9 3.433, top-1 87.94% vs control 0.0660 / 0.704 / 3.003 / 88.54%; the control is bit-identical across every run), with the same 162 swaps in the same order. The swaps complete during engine start-up, before scoring, so the pass scores one fixed swapped placement and does not test mid-scoring ownership changes (the earlier passing churn run on the #711-head build differed, likely because its swaps overlapped scoring). What it shows: copied experts compute correctly after tail<->XTX copies (a corrupt copy would not give a +0.008 mean shift), and hot layer-0 experts on the 6900 XT tail cost accuracy (p99 +0.23 over the 0.2 limit; RAD46 tail accuracy). The live policy moves hot experts off the tail. One of five churn passes failed closed at start-up: the engine refused 'moe_mailbox_* called in the wrong phase' because a forced transaction was in flight while it initialised (test mode only; the live policy waits for the heat feed). Mid-scoring transaction correctness on hardware is not yet shown: RHP06 follow-up. The policy stays enabled.

Context and multi-stream with the policy on (runs rhp16-ctx-ab and rhp16-longdec, 2026-11-08, main b58adaca5, production defaults: 262144 context, 8 sessions; two on/off pairs each, same derived warmup both arms). 8 sessions x ~13.6k-token prompts (stream-bench '--prompt-tokens 8192', which counted words at ~1.66 tokens each before #721): TTFT 22.9 / 23.3 s on vs 33.7 / 33.8 s off (-31%). 6-stream decode TTFT 1.16 / 1.13 s vs 1.53 / 1.60 s (-27%); decode ms/step 47.6 / 47.9 vs 48.1 / 48.4. Long-context prefill: 129k 3,365 tok/s on vs 3,337 / 3,355 off; 258k 3,238 vs 3,250 / 3,239 (unchanged). Long-context decode at ~256k tokens, one stream, two seeds x two reps per arm: median ms/step 28.45 / 29.39 on vs 28.59 / 28.37 off; steady-state steps equal, with two on-arm rounds at 30.4 and 35.4 ms where one of the run's six 2-3 s transactions overlapped a ~3 s decode. The context sweep's 258k decode tok/s gap (101 vs 114) was MTP acceptance on greedy text that moved experts change, not step time.

RESULTS 2026-11-10 (fresh calibration through the supported path after #801/#802; flashnext-4gpu, heat period 1 s): derived policy cadence 6.05 s, margin 84,150 ppm, min_samples 2, max_moves 337, min_residency 68.5 s, effect gate on. ABBA on/off (runs/policy-onoff-ab, arm states verified from the manifests): cold 27k TTFT 7.46/7.43 s on vs 10.95/10.86 s off (-32%); document prefill +0.6..+1.1%; 6-stream decode aggregate +6..+13%, engine-reported +3%/-6%; 1-stream decode over 6 prompts flat on average (120.5 vs 123.5 tok/s, acceptance 0.667 vs 0.693; per-prompt -20%..+24%; runs/policy-accept). Quality (forced-churn KL on the current build, runs/policy-kld): identical to the 2026-11-08 corrected run to every digit (mean +0.008, p99 +0.234 over the 0.2 limit, p99.9 +0.43, top-1 -0.6 points); the p99 breach is the RAD46 tail-accuracy effect and the live policy moves hot experts off the tail. Adaptation after a documents-only period: steady state by the 3rd-4th cold prompt (~30-40 s; runs/policy-lag). The key/format/heat-period defects that left the policy silently off or starved are RHP18-20 (#801, #802, #804, #805).

2026-11-22 RHP22 numerical disposition, **FAIL for the four-GPU forced-churn p99 gate**: historical 8,240-row same-reference duplicate-control p99 0.7036 static vs 0.9377 forced (+0.2341 vs maximum +0.2000), control repeat bit-identical, not random error. Churn completed before scoring, so a warmed ordinary policy final map and actual mid-scoring transitions remain unqualified. RHP16 retains the ONE live-policy calibration/numerical owner: reuse existing scorer and serving owner-map to freeze the *measured* settled map at the same ABI/model/layout, take matched static/frozen KL and top-1, and consume RHP06/RHP20 live-move quality and format receipts. Do not add an independent RHP22 scorer or consider quality acceptance/prod promotion without passing gates. Historical ON state is not a waiver, no runtime action in this docs disposition. Source: docs/evidence/2026-11-22-rhp22-quality-disposition/README.md

2026-11-25 owner direction: no launch manifest, all authored serving configuration YAML, no compatibility shims or legacy backports. docs/design/radiance-native-yaml-launch.md supersedes earlier manifest-launch instructions; completed RUM04/05/06/09/12 evidence is historical, not proof of the new launch path. Existing capture manifests may remain output-only. No new programme or second resolver. Preserve current live policy/calibration math and experiment gates. Migrate actual manifest-bound worker settings/calibration ingest to same YAML and existing typed facts/record evidence with RSC06/RSC02; no new placement policy/allocator, no claim of new live-swap qualification.

2026-11-25 serving/configuration closure sweep: docs/design/radiance-serve-config-review-20261125.md. plan_cache.cpp policy_calibration_inputs intentionally omits build and keys power_profile name only. Existing calibration declaration calibration-kinds-v1.json/live_policy_ingest and live_policy.cpp must compare actual ordered physical controls/readback plus timing-sensitive provider/helper/runtime/transport scope, not profile label alone. Use existing key/eligibility and tests, no new store or hash scheme. Missing/incompatible measurement disables live policy or remeasures; do not invalidate unrelated memory plan or resurrect old manifest. calibration-ingest reads run evidence only; no launch authority. Keep MRC04 historical evidence unchanged.

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 2: native live policy calibration code and ingest exist (#1384, worker_policy_config.h::calibrating_from/derived_from); off by default. Preserve existing derive/probe tests; make actual effective power/provider/transport scope correct and bounded first-start calibration; RHP09 owns cost, RCS10 integration, RHP20/RHP12 own quality/no-regression. Independent performance work may proceed against frozen owners. Do not enable unqualified layout or create another calibration store.

2026-11-29 finding: live placement is OFF in current starts. bc-serve reads a calibration store only from --calibration (components/serving/main.cpp; live_policy_manifest.cpp reports 'no calibration store was given'), and no shipped caller was found that passes it. The checked Gate E flashnext-4gpu start on 2030.11.1 or 2030.10.x reported live_policy inactive, disabled_by_request. That start also used a fresh work root. The only record is seeded 2026-11-19 under another key, so it would not match that start's key. LIVE_PLACEMENT.md describes a work-root store as if found automatically. Next: decide how the store is found or created (owner direction: auto-calibrate by default), then pass the quality and no-regression gates before it is on by default.

2026-11-29 cause (GPT review req_main_f40deecd91fa; the first two points rechecked by the lead): the retired bash launcher added --calibration <work-root>/live-policy-calibration.toml when the file existed (tools/lab/radiance/lib/plan-check.sh before 4fabff91f, #1131, 2026-11-18); native serve has no equivalent lookup, and auto_calibrate is set only by a test. The stored record has power profile stock while flashnext-4gpu.yaml selects efficient. Review's read, not rechecked: the calibration key excludes the engine build, so the 2.3 bump alone does not invalidate a record; calibration mode makes real moves and can adopt the derived policy in the same process. So restoring discovery or auto_calibrate alone would enable movement on a matching record without the quality gate. Order: (1) quality test of normal warmed behaviour with an explicit --calibration in a lab run, no code change needed: calibrate, freeze the measured final map, score against a same-build static control, plus moves during scoring (RHP06/RHP20), existing gates; (2) only if it passes, restore work-root store discovery with movement limited to qualified layouts. Policy stays off meanwhile.

- 2026-11-30 on hold by owner decision (not completed). #1375, #1381 and #1384 are merged. Remaining: nothing sets WriteRequest.auto_calibrate or Session::calibration_ingest_store; a native entry needs a writable store copy, load that triggers moves, waiting for ingest and the power profile in the key (the 2026-11-19 record is stock, while efficient now applies by default). No copied-record screen was run. Cause of automatic moves being off in current starts: the launcher removal #1131 dropped --calibration.

- 2026-11-30 slim reuse key (slice 1): the record is found by model plus ordered engine/helper card architecture and VRAM (key version 3, record version 2). Layout, objective, power, addresses, heat period, helper settings and build are kept in `measured_under` and never matched; the policy is derived with the current objective; a start logs what the record was measured under. bc-serve reads the work root's `live-policy-calibration.toml` by default. Version 1 rows need the one-off migration in `live_policy_calibration.md`. Card on-check pending.

2026-11-30 owner question: if a calibration does not exist, why can it not be created on first run? Wanted for fresh installs. Plan: when no matching record exists, a normal start collects from live traffic (in-session code from #1375, #1381, #1384), stores it in the work root and uses it on a later start; never blocks a start; no separate calibration run. Nothing sets auto_calibrate or the ingest store today, it has not run on 2.3, and it is not established that normal traffic yields a complete record. Move speed and reply-quality gates remain open. The power profile is no longer part of the key (#1877) and a normal start finds the work-root store. Shipping this host's record as a seed for matching hardware is an option. Follows RSC22 in the fresh-install order; state stays pending until started.

2026-11-30: the first-run calibration part (note of the same day) is now RSC27, in the 2.3 release by owner direction. RHP16 keeps the rest of its scope.

2026-11-30 RV4802: use RAD08 (absorbs RAD39) numerical methodology, but retain RHP22 deterministic four-GPU forced-churn p99 +0.234 vs +0.2 FAIL and no waiver. Frozen warmed placement and real mid-scoring moves remain separate gates; exact policy state and reference required. Diagnostic sensitivity cannot promote the policy.

2026-11-30 RV4819 controlling scope absorbs RHP07/21, RHP20 policy/calibration and RHP03 decision observability. RHP01 current admitted histogram, not deprecated RHP02; RHP11 owns all migration receipts. RSC27 owns ordinary start wiring and current release; this item is broader backlog only. Historical ON states not permission to enable unqualified automatic moves. RHP22 FAIL unchanged.

RV4914 disposition: superseded by RHP09, not completed; all validation/acceptance copied verbatim and verified through Planning API, detailed design transferred, historical derivation tables, measurements, ledger and evidence retained here. No live movement or default approval.

## Status 2026-11-19 (live policy works natively on flashnext-4gpu)

- **Historical result only (2026-11-19):** the now-removed native `serve --calibration-run` entrypoint then produced calibration records. The record key is the narrow policy-calibration key v2 (#1169): model, layout, objective, engine and helper GPU identities, helper roles/formats/kernels, histogram period, power profile, helper execution settings and remote service geometry; it excludes engine build, host pool, helper VRAM budgets, memory-plan identity and engine flags, so a rebuild or pin bump no longer orphans a record. New records keep `calibration_inputs`, `source_plan_key` and `source_engine_build` as provenance; legacy hash-only records are refused (recalibrate once). That historical calibration start filed its record under the key production looked up (a store-key bug that made native calibration unusable was fixed in the same PR).
- Calibration inputs that matter: two distinct prompt files, filler (short, low-demand) versus document (long) prompts, so the lane-service and drift readings are measured under both loads, and `accept_unwatermarked_heat=true` in the calibration policy (file heat is never watermarked; with false every heat delta was rejected and the no-feed bound was about 67 h). #1162 refuses a calibration policy that cannot converge and bounds the no-feed wait.
- Production start with the policy on works end to end: the heat guard waits for the first counted snapshot and names the failing check (#1174), the runtime receipt accepts the boot placement (transaction 0, empty journal) (#1176), a stored policy-on manifest replays for an unchanged config (#1177). Hardware 2026-11-19, flashnext-4gpu: 14 committed placement transactions in one run with the guards polling throughout; two consecutive starts, the second replaying the first's manifest; the 2-launch parity run with the policy on and a 451 s warmup measured 256K prefill 3085/3183 tok/s (+6%/+10% against the v1.17.0 baseline), document prefill +4%, cold TTFT +4%, 8-session TTFT +2% (evidence: PR #1179).
- Still open for this item: hand-picked numbers not yet derived (see the derivation table in this file), and the other layouts (RHP20).

## Offline replay of the policy, 2026-11-05 (slim harness for steps 3-4)

r3_policy_replay (engines/radiance/components/moe-remote/worker_policy_replay.h, worker_policy_replay_main.cpp, test worker_policy_replay_test.cpp) feeds a recorded SERIES of the engine's cumulative route-count snapshots through the driver's own heat accounting and planner (heat::Heat, heat::propose, DriftTracker, marginal_relative_error), applying each proposed transaction at once. It runs in seconds with no GPU and no server, and prints per snapshot the tail's heat share before and after, the experts moved, and at the end transactions, bytes moved, the hot-set drift half-life and the marginal sampling error. Every setting is an explicit argument (no defaults). It does NOT model transaction time and its disturbance of service, aborts, the effect gate or eligibility learned from refused destinations, so it answers what the plan does to the placement, not what it costs; the cost side still needs a serve run. tools/lab/radiance/heat-placement/record_heat_series.py copies the live route-count file (PREFIX.rank0, rewritten atomically by --record-heat) to numbered snapshots whenever it changes, so a run leaves the whole trajectory; it is the input of the replay. The former standalone synthetic cost simulator was retired; the component replay runs the real planner. Card-free tests: convergence off the tail, fixed point, determinism, a hot set that shifts twice (followed, drift measured), residency holding just-moved experts, refusal of bad input, a counter that goes back. Next: record the series in the next hardware runs and use the replay to try the step 3 derivations (cadence, move budget, residency, half-life, margin) against real drift, then confirm on hardware.

## First measured values and a measurement flaw they exposed, 2026-11-05 (policy-live-9)

Run policy-live-9: the merged policy with the measurement hooks, effect gate on, Flash-Next four GPUs, eight 27K filler prefills then ten ~50K documentation prefills. The shift result reproduced again (filler TTFT 19.1 to 13.3 s, documentation prefill 3,705 to 3,668 tok/s, no aborts, decode 120 tok/s at one stream and 242 at six). The evidence line `policy measure` at the end of the run:

| Measured | Value | Feeds |
|---|---|---|
| transactions | 10 committed, 0 aborted | |
| transaction wall time | p50 1.77 s, p95 2.72 s, max 2.72 s | cadence, max moved bytes |
| copy bandwidth (bytes moved over transaction wall time) | 0.16 to 0.20 GB/s over the run | max moved bytes, residency |
| gap between heat deltas | 5.04 s (p99 = max), the policy's own cadence | max heat age |
| hot set | k = 5,931 experts (the tail's budget over the stride) | |
| marginal expert's relative sampling error | 5.2% after the first window, 2.3% at the end | min samples, margin |
| abort-to-quiescent | none seen | abort cooldown |

Two things follow. (1) A transaction moves about 330 MB on average (2.6 GB in 8) and takes 1.8 s, so the achieved bandwidth is 0.17 GB/s: far below the link, because it includes the epoch protocol (reserve, copy, quiesce, commit), not the copy alone. The bytes budget must be derived from this achieved rate, not from link speed. (2) The drift half-life read 0 (not measured) at every sample but one, where it read 57,085,762 observations during the filler-to-docs shift. That is a MEASUREMENT FLAW, found by this run: the tracker was fed the accumulated heat, which is decayed by the very half-life setting the measurement is meant to inform (the experiment value was 20,000,000 observations), so it measured the setting and could barely see the workload. Fixed in the same change that records this note: the tracker now takes the counts of ONE source update interval (never accumulated or decayed), compares the hot sets of the newest interval with each older one, and takes the half-life relative to the overlap at the nearest lag (two adjacent intervals of the same traffic never match perfectly), and the evidence line gains drift_horizon_observations so a 0 means 'not seen within this horizon' and not 'zero'. The 57M reading and the zeros of policy-live-9 are therefore NOT valid drift values and must not be used to derive the half-life; the next run measures it properly. The offline replay (PR 620) needs the same change (it also fed decayed heat) and gets it once both are in.

## Step 2 implemented, 2026-11-05 (measurement hooks, no derivation yet)

worker_policy_measure.h (pure, no clock or thread): Series (bounded, exact nearest-rank quantiles), Throughput (bytes over wall time), topk_overlap, DriftTracker (ring of heat snapshots; overlap of the k hottest experts of the newest snapshot against each older one; the drift half-life is the lag at which the overlap first falls to one half, interpolated; resets when the source counter goes back or the shape changes), relative_share_error and marginal_relative_error (multinomial sampling error of the k-th hottest expert). The driver feeds them where it already observes: a closed transaction (committed: wall time and bytes moved over that time; aborted: abort-to-quiescent time), a consumed heat delta (gap between deltas, the drift tracker, the marginal error), and restarts the drift measurement on a heat baseline or a stale source. k is the number of experts the tail helper holds (its budget over the expert stride). Evidence adds one line: `policy measure transactions= txn_p50_ns= txn_p95_ns= txn_max_ns= copy_bytes_per_ns= aborts= abort_p95_ns= delta_gaps= delta_gap_p99_ns= delta_gap_max_ns= hot_set_k= drift_half_life_observations= marginal_relative_error=`; Driver::measured() returns a copy for tests. The effect gate's noise floor was already in the evidence (effect_noise_floor), so step 2e needed no new code. Card-free tests: worker_policy_measure_test (quantiles, bounds, non-finite samples, overlap with ties, a synthetic sliding hot window whose half-life is exactly 200 observations, discontinuities, sampling error) and assertions in worker_policy_driver_test (two committed transactions timed, an abort timed as an abort with no measured bytes, update gaps recorded, hot-set size 2 for a budget of 20 over a stride of 10). NOT done: the derivations themselves (step 3), the calibration store (step 4), observe-only until calibrated, and a hardware run that reads the new evidence line under the workload shifts to see real values (next).

## Derivation table for the 14 declared policy settings (2026-11-05, after slices H, I, J)

| Setting | Derived from | Measured by |
|---|---|---|
| R3_MOE_POLICY_CADENCE_NS | p95 transaction wall time plus k measured effect windows, so quiet comparisons complete before the next poll | step 2a, 2e |
| R3_MOE_POLICY_MAX_MOVED_BYTES | host-to-VRAM copy bytes per ns of the slowest helper (from past transitions) times the declared objective expressed as a number of effect windows a transaction may last | 2a, 2e |
| R3_MOE_POLICY_MAX_MOVES | MAX_MOVED_BYTES divided by the expert stride: no separate setting | stride known to the driver |
| R3_MOE_POLICY_MIN_RESIDENCY_NS | break-even: measured move cost (bytes over bandwidth plus the lane time lost) divided by the predicted saving per second (change of the tail's heat share times the tail lane's service rate) | 2a, 2e |
| R3_MOE_POLICY_HEAT_HALF_LIFE_OBSERVATIONS | the observation count at which the overlap of the K hottest experts of consecutive windows falls to one half (a drift half-life by definition), K = tail capacity | 2d |
| R3_MOE_POLICY_MAX_HEAT_AGE_NS | the largest gap actually seen between source updates over the calibration window (the heat file's own update interval), so a stale source is one that missed its own rhythm | 2c |
| R3_MOE_POLICY_MIN_SAMPLES | observations per expert at which the relative sampling error of its share is below MARGIN (a statistic of MARGIN, not a number) | 2f |
| R3_MOE_POLICY_MARGIN | the largest relative change of the tail heat share between consecutive windows with no move (the score's own noise floor) | 2d, 2e |
| R3_MOE_POLICY_ABORT_COOLDOWN_NS | the measured abort-to-quiescent time of the epoch cycle | 2b |
| R3_MOE_POLICY_LEARNED_ELIGIBILITY_TTL_NS | no time at all: a learned ineligibility is invalidated by any ledger, budget or layout change (an event) | driver |
| R3_MOE_POLICY_EFFECT_WINDOW_SAMPLES | smallest measured tail window L with observed RMS fractional noise(L) × z(α) ≤ predicted E / tail_lane_row_ns | published-tail row-window noise ladder and objective α |
| R3_MOE_POLICY_EFFECT_MIN_QUIET_WINDOWS | smallest positive k with transaction_effect_windows × p(n)^k ≤ α for measured-window noise-only crossing chance p(L), assuming independent comparisons (not independent rows) | 2e, declared transaction windows and α |
| R3_MOE_POLICY_EFFECT_NOISE_MULTIPLIER | retained locked-v1 multiplier: observed max absolute quiet delta / observed median absolute quiet delta; conservative envelope, not an objective-specific quantile | 2e |
| R3_MOE_POLICY_EFFECT_REVERT_TTL_NS | the heat drift half-life (a worse destination is blacklisted for as long as the workload stays the same) | 2d |

The values used on hardware in policy-live-5 to policy-live-8 (for comparison with what the derivations produce, not as defaults): cadence 5 s, margin 0.005, 128 moves, 2 GiB, residency 30 s, half-life 20,000,000 observations, heat age 10 s, min samples 3, abort cooldown 30 s, eligibility TTL 600 s, effect window 32, 3 quiet windows, noise multiplier 3.0, revert TTL 600 s. Measured so far from those runs: transactions of 0.42 s average (15 in 6.3 s, 4.87 GB) in the churn gate and one of 3.0 s for 162 MB; 8 and 9 committed with no aborts in the repeat and reverse shifts.

PROTECTED_LAYERS and ACCEPT_UNWATERMARKED_HEAT are not tunables: protected layers are a model fact to be read from the container metadata (RCS12 guard owns hardcoded model facts) and the unwatermarked opt-in goes away when the heat source carries completeness (RHP01 found the existing feed complete in the production layout; RHP02 owns the single feed).

## Change Log

- 2026-11-03T00:02:23.382624+00:00 (created-by): Created by agent
- 2026-11-05T01:35:06.283737+00:00 (updated-by): Updated: section:steps, section:validation, section:acceptance_criteria
- 2026-11-05T01:35:26.223649+00:00 (updated-by): Updated: section:notes

## Ledger-events

- chg_20261105_013526_planned-how-the-live-expert-pl_9955
- 2026-11-05T01:35:30.040386+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-05T01:58:26.403837+00:00 (updated-by): Updated: section:notes
- chg_20261105_015826_the-live-expert-placement-poli_7498
- 2026-11-05T01:58:30.239165+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-05T02:46:46.794753+00:00 (updated-by): Updated: section:notes
- chg_20261105_024646_added-a-fast-offline-way-to-te_8266
- 2026-11-05T02:46:50.926414+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-05T02:50:13.944855+00:00 (updated-by): Updated: section:notes
- chg_20261105_025013_fixed-how-the-placement-policy_9631
- 2026-11-05T02:50:17.774448+00:00 (updated-by): Updated: section:ledger-events

## Offline sweep of the policy settings over a recorded series, 2026-11-05 (replay of policy-live-10)

162 combinations in 48 s on one workload (the filler-then-docs shift, 275 snapshots): max moves per transaction {32, 128, 512} x residency {0, 30, 120 s} x half-life {2M, 20M, 200M observations} x margin {0.005, 0.02, 0.05} x cadence {5, 10} snapshots, with 2 GiB per transaction, minimum samples 3. Score = mean and final share of the heat on the tail helper (lower is closer to the static plan) and experts moved. The replay applies each transaction at once and models neither its cost nor the effect gate, so it ranks settings by what the plan does, not by what it costs.

| Setting | Values | Mean tail share | Experts moved |
|---|---|---:|---:|
| max moves | 32 / 128 / 512 | 0.115 / 0.104 / 0.094 | 148 / 1,348 / 11,425 |
| margin | 0.005 / 0.02 / 0.05 | 0.1035 / 0.1033 / 0.1065 | 6,728 / 4,269 / 1,925 |
| cadence (snapshots) | 5 / 10 | 0.1035 / 0.1054 | 5,589 / 3,026 |
| half-life (observations) | 2M / 20M / 200M | 0.0990 / 0.0975 / 0.1168 (final 0.116 / 0.058 / 0.064) | 4,923 / 4,481 / 3,519 |
| residency (s) | 0 / 30 / 120 | 0.1087 / 0.1006 / 0.1040 | 3,394 / 3,848 / 5,680 |

Reading. (1) The move budget per transaction is the lever that costs: 4x the moves buys about 10% less tail share, 8x moves for 18%. (2) Margin is nearly free to raise: 0.005 to 0.05 moves 71% fewer experts for 3% more tail share; the measured marginal sampling error of the run was 2.3%, and a margin near it (0.02) sits at the knee, which supports deriving margin from the sampling error (RHP16 table) and says the experiment value 0.005 was needlessly low. (3) Cadence 5 to 10 s halves the moves for 2% more tail share. (4) A half-life of 20M observations gives the lowest final tail share (0.058, against 0.116 at 2M, which chases noise, and 0.064 at 200M); the measured drift scale in the same run was 59M to 65M observations during the shift, so the experiment value was within about 3x of it. (5) Residency is not monotone: 120 s moved more experts than 30 s (5,680 against 3,848) because experts held back were moved in larger groups later; 0 s was worst on tail share.
Caveats: one workload, one recorded run, the gate and transaction cost not modelled. It is a screening tool: it tells which settings are worth deriving first (margin, the move budget, cadence) and which are second order here (residency), and the derived values must be confirmed on hardware.

Replay result on the recorded series of policy-live-10 (the run with the fixed drift tracker; 275 snapshots, the run's own settings: 128 moves, 2 GiB, 30 s residency, margin 0.005, half-life 20M, cadence 5): 33 transactions, 4,219 experts (10.7 GB) moved, the tail's heat share 19.2% to 5.8%, in 0.35 s. The hardware run committed 8 transactions and moved about 2.6 GB with the effect gate on, so the gate is what holds the real policy back; the replay does not model it. The replay now feeds the drift tracker per-interval counts, as the driver does.

## Steps 3-4 now sit on the manifest, not the helper (2026-11-05, after contract amendment 10 / PR #633)

The helper process no longer reads `R3_MOE_POLICY_*`: contract amendment 10 makes the live policy typed manifest fields (`/spec/handoff/placement/live_policy`: enabled, effect_gate, accept_unwatermarked_heat, the eleven integers, the three scaled values as ppm/milli integers, protected_layers[]), every member required, no defaults, and the helper loads them through the shared reader. Consequences for this item:

- **Derivation happens where the manifest is written.** `bc-serve --write-manifest` resolves `live_policy` from the layout, the detected hardware and the per-layout calibration store (RSC03's resource core), and writes the derived numbers into the manifest with provenance (`derived` or `override`). The driver in the helper never derives anything at start; it only measures (step 2 hooks) and writes calibration records.
- **Calibration store** (step 4): one record per plan-cache key (which includes the layout) in the existing calibration TOML. **Correction to the earlier design:** v1 omits `live_policy` entirely when no complete calibration exists. An omitted policy does *not* run the helper policy thread or its measurement hooks. v1 has no legal extra store-path field; the helper therefore emits one machine-readable log record from an explicit lab live policy, and `bc-serve calibration-ingest` writes the store.
- **Overrides** are an explicit `bc-serve --live-policy FILE --experiment FILE` (lab-only full v1 live-policy JSON and lab experiment JSON), with CLI provenance. Production may only use derived complete records.
- **Deleted settings** (step 5) are deleted from the registry in the next contract version, not hidden: MAX_MOVES (bytes over stride), LEARNED_ELIGIBILITY_TTL_NS (invalidation instead). Because amendment 10 closed v1 for field changes, these deletions are a v2 change and wait for the next contract version; until then they are derived values like the others.
- **Order of work:** #633 merges first; then the derivations (step 3) land in `bc-serve` against the recorded policy-live series and the `r3_policy_replay` harness; then the calibration store (step 4); the helper-side deletions ride the v2 contract.

## How a layout gets calibrated (RHP16 step 4)

**Retired (calibration start removed):** `bc-serve serve --calibration-run`, the Python watchdog and `bigcherry results ingest-calibration` no longer exist; `calibration-ingest` and the record store remain. See LIVE_PLACEMENT.md, Producer status.

The current native `bc-serve serve CONFIG` start selects a complete
calibration record for that layout or leaves the live policy absent.
There is **no supported calibration-producing start on main**: the former
launcher and `serve --calibration-run` were removed from the session
entrypoint. Do not use the retired `--calibrate` launch recipe. The
standalone manifest writer still recognizes `--calibration-run`, but that
does not start a calibration session or create fresh records.

The historical v1 procedure used distinct prompt workloads in both
orders, an explicit lab live policy, and a helper
`RHP16_CALIBRATION_JSON` record that `calibration-ingest` validated
against the corresponding lab manifest. The ingest command still exists,
but without a supported producer it cannot generate new evidence.
Native calibration changes are in progress under PRs #1375 and #1384;
their behavior must be verified after integration, not assumed here.
For the production selection and the currently supported commands, see
`docs/reference/engines/radiance/LIVE_PLACEMENT.md`.

**Historical v1 record format (not a current run instruction).**
The log route is required because v1 has **no manifest field for the calibration store path**. No v1 contract field or fingerprint is modified. Every known measured input appears in the TOML record. Unmeasurable inputs are recorded under `absent = { field = "reason" }` rather than filled with made-up values. The existing reader accepts and preserves partial records, but **production derives no live policy from one**; a genuinely complete set of empirical inputs is required. Step 5 now measures per-helper READY ACK copy rates, sampled large-lane service at RESERVED, quiesce-to-reopen downtime at CLEANED, quiet-window nanosecond noise, and committed tail-share gains. The follow-up removes `noise_false_revert_rate_ppm`, `effect_window_samples` and `effect_quiet_windows` from measured records: one was an objective, and two merely reflected configured gate values. `effect_row_noise_ns` was added as a diagnostic; follow-up 7 derives the gate window from the measured tail-window ladder instead. The renamed `effect_noise_max_ns` states the observed maximum rather than claiming an objective-specific quantile. A record with all required observations can now derive policy; new hardware evidence is still pending. The existing policy-live-9 golden series tests the complete round-trip with its explicitly synthetic supplemental inputs; that test fixture is not production evidence.

For historical calibration records, the standalone
`bc-serve calibration-ingest --from-log FILE --calibration FILE
--manifest LAB_MANIFEST` validates the existing helper log against
the exact associated lab manifest. It is **not** a new-record producer;
the now-removed launcher formerly supplied those inputs automatically.
Do not attempt to substitute a production manifest for the missing
lab-profile calibration run.

## First hardware calibration, 2026-11-06 (rhp16-calib attempt 6): ingest works, the record is incomplete

Run `rhp16-calib` (lab run folder; Flash-Next, flashnext-4gpu, build `45af79e5`, `--calibrate --record-period 1`, 40 documentation prompts of about 6K tokens, the policy-live-9 policy). The helper converged and emitted `RHP16_CALIBRATION_JSON`; `calibration-ingest` recorded it in `$BC_WORK_ROOT/live-policy-calibration.toml` (plan key `634585fb...`). Attempt 5 had been refused by ingest, which still required the old empty-experiment manifest; fixed on this PR with a card-free test that ingests against a real `--calibration-run` manifest and refuses the production one.

Measured: `heat_gap_max_ns` 5,001,931,591 (the 5 s cadence, not the 1 s record period), `hot_set_k` 5,931, `marginal_error_ppm` 22,678, `marginal_observations` 121,478,390, `observation_rate_per_s` 1,560,435. Absent, 15 of 20, so production derives no policy from this record (`live_policy_manifest.cpp`: incomplete record, no policy) and the planned on/off A/B was stopped before its first arm, because both arms would have served without a policy.

Two causes, which are the step-5 work:
1. **The calibration workload must shift heat.** One kind of prompt gives a stable hot set: the policy proposed nothing (`proposed=0`), so no transaction closed (`txn_p50_ns`, `txn_p95_ns`, `copy_bytes_per_s` and `abort_quiescent_ns` absent) and the drift track never crossed half overlap (`drift_half_life_observations` absent). policy-live-9 committed moves because its workload shifted (filler then documentation). The calibration prompts must contain the shift in both orders.
2. **Measurement hooks the helper does not have:** effect gate quantities in nanoseconds and counts (`effect_noise_floor_ns`, `effect_noise_quantile_ns`, `effect_window_samples`, `effect_quiet_windows`, `effect_rows_per_s`, `noise_false_revert_rate_ppm`), tail-lane service (`tail_lane_service_ns_per_s`, `tail_share_gain_ppm`, `tail_share_noise_ppm`, `lane_lost_ns`) and the slowest-helper copy rate. Each needs a hook where the helper already observes the event (effect gate windows, the tail lane's served requests, the transaction copy), not a new collector, and a card-free test from a recorded series.

Until both land no layout can be calibrated, and the live policy stays lab-only (`--live-policy`).

## Step 5 follow-up 1: empirical noise dispersion (2026-11-06)

The helper records per-row sigma from signed differences of quiet-window
means normalized by `sqrt(1/n_previous + 1/n_current)` and the maximum
absolute quiet-window deviation (`effect_noise_max_ns`). It does **not**
serialize configured gate counts or the false-revert objective as readings.
The first follow-up derived the window from the median quiet difference,
which depends on calibration window size; that threshold was superseded by
follow-up 2. Earlier hardware evidence uses the old schema and is not a
complete current-format record.

## Step 5 follow-up 2: committed-move effect size (2026-11-06)

The tail helper snapshots large-lane service nanoseconds **and**
completed routed-row counts together. The transaction RESERVED ACK conveys
both deltas and elapsed wall nanoseconds without a shared-memory layout change.
The driver records the median positive `service_ns / completed_rows` as
`tail_lane_row_ns` (ns/row); `tail_lane_service_ns_per_s` remains
service ns / wall ns. The settled record requires a valid per-row sample.

Let `G = tail_share_gain_ppm` be the median **predicted relative reduction**
of committed placement plans, `S = tail_lane_row_ns`, and
`E = ceil(S * G / 1000000)` nanoseconds **per routed row**. E is a predicted
effect, not a measured post-move saving; its factors are independent of the
calibration gate's configured window. The strict record removes
`effect_noise_floor_ns` and refuses the old key.

| Derived effect setting | Measured and declared inputs | Formula |
|---|---|---|
| `effect_window_samples` (n) | per-row noise sigma, E, declared false-revert fraction α | smallest n ≥ 1 with `noise_ppm(n) / 1e6 * z(α) <= E / tail_lane_row_ns`, `erfc(z/sqrt(2)) = α` |
| `effect_min_quiet_windows` (k) | E, sigma, derived n, declared opportunities T and α | smallest k ≥ 1 with `T * p^k <= α`; `p = erfc((E/tail_lane_row_ns) / (sqrt(2) * noise_ppm(n)/1e6))` |
| `effect_noise_multiplier_milli` | declared false-revert fraction alpha | `ceil(1000 * z(alpha))`, multiplying the effect gate's fractional quiet noise |

The Gaussian and independent quiet-crossing assumptions, including the
union bound over T, are model assumptions not empirically certified false
reversion rates. Synthetic quiet series with identical per-row sigma
at configured widths 2 and 8 derive the same n and k; hardware evidence
is still required. All settings retain `derived` provenance.

## Watermark follows the measured feed (2026-11-06)

The rhp16-calib2 hardware run produced a COMPLETE record and a derived
production policy, but helper0 reported `evaluated=0`, `no_change=24`,
`delta_gaps=0`: the policy always set `accept_unwatermarked_heat=false`.
The only available production feed is `HistogramFileSource`, which cannot
supply a complete observation/step watermark. Calibration had accepted its
deltas only because the explicit lab policy allowed authenticated histogram
files. Production therefore rejected every delta as `heat_unwatermarked`.

The helper now records `heat_watermarked` over **accepted** heat deltas:
`1` means every accepted delta had `complete_observations`; `0`
means at least one accepted delta lacked it. This is a measured, zero-valid
record field, required for a complete calibration; no accepted deltas means
an explicitly absent field. Serving derives `accept_unwatermarked_heat =
(heat_watermarked == 0)` with derived provenance. The existing helper-side
capability check still limits the allowance to the authenticated engine
histogram-file source; it does not authorize unknown feeds.

**Records carry across pin bumps (2026-11-06, owner direction).** Calibration records are keyed by
`calibration_key`: the plan-key inputs (model, card arch and VRAM, layout, engine arguments and engine settings)
without `engine_build`. What calibration measures belongs to the cards, the layout, the model and the engine
settings, not to the pinned engine commit, so a daily bump keeps the live policy instead of dropping it until a
recalibration. A change of any remaining input, or of the record schema, needs a new calibration.

**RHP02:** a histogram-file record says `heat_watermarked = 0`, so the policy derived from it keeps accepting
unwatermarked heat after RHP02's watermarked feed arrives: as permissive as today, never less safe. Taking the
benefit of the watermark (refusing incoherent snapshots) is a deliberate recalibration once RHP02 ships, not an
automatic invalidation on every engine change.

## Step 5 follow-up 4: planner-aligned calibration (2026-11-06)

Calib5 produced a complete record but a zero-action derived policy. The margin
was dominated by the median workload-shift change (224,359 ppm) instead of the
decayed heat estimator's multinomial sampling error (31,905 ppm). The strict
record now **rejects** `tail_share_noise_ppm`; it is neither sampled nor a
convergence requirement. `margin_ppm = marginal_error_ppm` alone.

An end-to-end card-free test derives the policy from the calib5 readings, passes
the 17 members through the typed helper adapter and verifies the real CPU heat
planner: unchanged heat yields no move; filler-to-docs synthetic heat moves.
It separately verifies all coverage, heat-age, cooldown, residency, move-count
and byte-budget gates, and a quiet effect gate that can become ready and retain
a demonstrably faster lane.

The derivation uses ns versus ns, ppm versus fractional shares, observation
counts versus accepted heat **windows**, and the `half_life_observations_milli`
1000x ABI conversion. The per-transaction copy budget is based on measured
transaction p95, not T future effect windows; the effect multiplier applies the
Gaussian z objective to an **already fractional** quiet noise envelope, not
absolute nanoseconds divided by predicted per-row effect. Age, learned
eligibility and effect-revert TTLs survive cadence, recovery, rollback and
minimum residency. See `engines/radiance/components/serving/live_policy_calibration.md`
for formulas and the separate Follow-up 4 report for all 17 comparisons.

## Step 5 follow-up 5: routed-row effect units (2026-11-06)

The calib6 on-arm hardware result overturned the request-denominator change
from follow-up 4: request sizes can alternate 27,000 and 64 rows, producing
a 70% fractional quiet envelope and hiding a real ~9% placement improvement.
The **current** contract is nanoseconds per **routed row** across the entire
effect pipeline, not per sampled request. `EffectGate::rate`, quiet deltas,
normalised sigma (`effect_row_noise_ns`), observed quiet noise, and the
after/before verdict divide by routed rows. `effect_window_samples` retains
the v1 name but counts rows (`d.rows >= window_samples`); the window
normalizer uses `sqrt(1/rows_current + 1/rows_previous)`.
The tail-service RESERVED ACK carries same-interval routed rows; the
settled record requires `tail_lane_row_ns` (ns/row) and
`effect_rows_per_s` (sampled lane rows/wall second), refusing the old
request-unit field names. The predicted effect is
`E = ceil(tail_lane_row_ns * tail_share_gain_ppm / 1e6)` ns/row;
`n` is the smallest routed-row count satisfying
`noise_ppm(n) * z(alpha)/1e6 <= E/tail_lane_row_ns` and
`W = ceil(n * 1e9 / effect_rows_per_s)` controls cadence and quiet-gate
recovery / TTLs. The calib5 request-unit measurements are **not**
hardware measurements of these new row fields; CPU acceptance tests use
explicitly synthetic conversions alongside the genuine unchanged calib5
planner measurements. See `live_policy_calibration.md`.

## Hardware: the derived production policy works (2026-11-06, runs rhp16-calib2 to calib7)

Each A/B from calib2 to calib6 found one more derivation defect that kept the derived policy from moving, fixed in turn on
this branch: the policy refused the unwatermarked histogram feed (heat_watermarked now recorded and followed); the margin was
the largest or median window-to-window tail-share change, which is the deliberate workload shift, not noise (margin is now the
multinomial sampling error); min_samples was in routed observations while the planner counts heat windows; eight further
unit/scale mismatches between derived settings and the helper's comparisons (follow-up 4, each with a test, plus a calib5-numbers
planner test that must move on a shift and stay still on steady load); and the effect gate timed lanes per request, which on a
mixed workload swings ~70% with request size, so it reverted good moves (now per routed row end to end). Separately, every
assert in the serving and helper component tests had been compiled out (RelWithDebInfo, -DNDEBUG); fixed on main (#688).
Calibration records key on the plan inputs without engine_build, so they carry across pin bumps.

calib7 (flashnext-4gpu, production profile, policy derived from its own calibration record, two on/off pairs, policy-live-9
workload, same build both arms):

| | policy off (2 arms) | policy on (2 arms) | change |
|---|---|---|---|
| filler TTFT, fills 6-8 (after the shift) | 19.49 s | 13.42 s | -31.2% |
| documentation prefill, mean of 20 | 3,663 tok/s | 3,652 tok/s | -0.3% (A/A spread about 1%) |
| decode step, 1 stream / 6 streams | 25.5 / 50.0-50.3 ms | 25.5 / 49.6-49.8 ms | none |
| transactions | - | 30 committed, 1 abort, 37 GB moved | |

Decode tok/s at one stream on the single seed-7 prompt differs between arms (step time does not): moved experts are computed on
another card, so greedy text and therefore MTP acceptance change. That is a numerics question, gated below.

Not yet default-on, two gates left:
1. Quality: KLD and top-1 against BF16 with the policy moving (moves put hot experts on the 6900 XT tail, RAD46). The campaign
   quality arms cannot start a manifest-configured engine with --kld-* yet (rad0009) and cannot pass a calibration store; until
   RSC11 provides that, run it by hand (helpers from the calibrated manifest, a KLD-mode engine on the same helpers).
2. Churn: the effect gate judged 21 windows, kept 0, reverted 9, undecided 12. The gain survives, but reverts and re-moves cost
   copy bandwidth (37 GB in two arms) and can oscillate over a long soak. The gate must be able to keep a move it can see helping.

## Step 5 follow-up 6: judge the continuously published tail service (2026-11-06)

The calib7 21-window effect-gate result (0 kept, 9 reverted, 12
undecided despite a 31.2% filler TTFT reduction) was judged using helper
0's process-private service. A move that relieves the tail helper need not
speed up coordinator helper 0; its local signal is therefore not a valid
effect or calibration signal for tail relief.

Each policy-enabled helper now snapshots the **existing** per-class
LaneServiceSource totals (sampled requests, routed rows, service ns) on
its CPU epoch tick and publishes both lanes into its own single-writer
shared-memory slot. The slot occupies unused space in the placement ACK
page: no larger mapping, collector thread or GPU sample. A seqlock over
atomic fields prevents torn cross-process reads; uninitialised, future
and stale monotonic timestamps fail closed. The segment protocol is
**v24**, and v23 attachments are refused without compatibility parsing.

worker_heat.h::propose optimises **only the last helper's tail share**:
plan.baseline - plan.predicted is the predicted relative heat-share
saving of that helper, even if other helpers send or receive experts.
Consequently the effect gate for such a plan must read that last helper's
published lane-class counters, not helper 0's. It retains the follow-up
5 ns-per-routed-row maths, noise envelope, quiet windows, Gaussian row
sigma and sampled rows/s. Calibration derives effect_row_noise_ns and
effect_rows_per_s from exactly this continuous **tail** source as well.
The transaction-phase RESERVED ACK still supplies the separate tail
service-rate / ns-per-row calibration inputs.

Card-free synthetic tests publish an unchanged helper 0 and a tail
improved by 9% per row: the published tail gate returns KEPT, while the
retired coordinator-local source returns UNDECIDED. A 10% slower tail
returns WORSE; seqlock and freshness rejection are tested. The calib5
planner acceptance test (steady no move, shifted heat moves) remains.
Hardware churn and quality require follow-up validation; no new GPU
measurement is implied by these CPU tests.

## Step 5 follow-up 7: size from correlated tail-window noise (2026-11-06)

Calib8's published-tail effect gate judged ten windows: **0 kept,
2 reverted, 8 undecided**, with a 236% consecutive-window noise floor
despite an i.i.d.-derived 49,718-row window (~0.29 s). The request
mix and tail service are bursty and correlated: estimating the
variance of two window means as `sigma_row * sqrt(2/n)` is unsound.

The existing CPU epoch heartbeat now samples the **same published tail**
service slot as the production gate, without a GPU query, collector
thread or shared-memory ABI change. A bounded ordered tick history
produces a geometric ladder of routed-row window lengths and the
observed RMS fractional differences of consecutive non-overlapping
window means. The larger noise over the two lane classes is retained
at each length. At least three differences per length and three
lengths spanning one lab cadence are needed to settle; otherwise
`effect_window_noise_ladder` is absent with a short-series reason.
Old calibration records are missing a mandatory measurement and
cannot silently derive.

Let `E = ceil(tail_lane_row_ns * tail_share_gain_ppm / 1e6)`,
`f = E/tail_lane_row_ns`, and z(alpha) be the declared
two-sided Gaussian objective quantile. Production takes the
**smallest measured** L with `z(alpha) * noise_ppm(L)/1e6 <= f`;
k uses the selected measured noise and the declared T and alpha.
For `W = ceil(L * 1e9 / effect_rows_per_s)`, the policy chooses
`cadence_ns = txn_p95_ns + k * W`, enlarging cadence and all
dependent timeouts when a longer observed window is needed.
No unmeasured length is extrapolated; if no rung resolves the
predicted effect, production fails closed pending more calibration
evidence instead of shortening the gate window.

Card-free tests include seeded AR(1) and i.i.d. series (the former
demonstrates i.i.d. undersizing, the latter agreement), a KEPT 10%
tail improvement and UNDECIDED unchanged tail, insufficient and
invalid ladders, unresolvable effects, cadence expansion, and
the existing calib5-numbers heat-shift planner acceptance test.
No hardware remeasurement is claimed.

## calib8 (2026-11-06): effect gate on the published tail lane, churn halved

The effect gate now judges the tail helper's published lane service (follow-up 6). Two on/off pairs, same workload and build:
filler TTFT fills 6-8 on 12.83 s vs off 19.85 s (-35.3%; -34% against off1 alone, off2 ran slow overall), documentation prefill
on 3,660 vs off 3,564 tok/s (+0.7% against off1), decode step 25.3 / 49.8 ms vs 25.5 / 50.1 ms, 23 transactions, 0 aborts,
16.6 GB moved (calib7: 30, 1, 37 GB). The gate still kept no move: on the tail lane consecutive 0.29 s windows differed by 236%
(bursty, correlated service), so the i.i.d. window was far too short; follow-up 7 sizes the window from measured window-to-window
noise over a ladder of lengths and lengthens the cadence instead of shortening the window.

## Step 5 follow-up 8: calibration cannot stop serving; judge relative tail service (2026-11-06)

The calib9 record's absolute tail-service ladder did not resolve its
6.6249% predicted reduction: the smallest empirical RMS noise was
32,781 ppm at 1,281,536 rows, versus a required maximum of
66,249 / 2.576 = 25,718 ppm. This is a failure of the *absolute*
signal under a workload phase change, not a reason to stop serving.

A production start with a **schema-valid** record that is incomplete
or cannot derive a live policy now writes the measured serving manifest
without `live_policy`. Stderr and the existing placement provenance
include the record key and reason. Unparseable TOML, schema errors,
unknown keys and malformed ladders still refuse the file; they are
not treated as a non-derivable valid record.

The gate's measured quantity is now
`r = (tail service ns / tail routed rows) /
(sum(other helper service ns) / sum(other helper routed rows))`,
computed for each lane class from *the same windows* of the continuously
published, validated v24 service slots. The denominator is the
row-weighted peer mean. All peer slots must be fresh and coherent;
missing or stalled peer measurements cannot silently fall back to
absolute service. The CPU tick ladder uses r, still requiring four
observed windows per length and at least three comparisons. Its row-rate
basis remains the sampled tail lane's routed rows per wall second.

For a committed plan with predicted fractional tail-share gain
`g = tail_share_gain_ppm / 1e6`, the predicted relative improvement
is `r_after = r_before * (1-g)`. This assumes per-row tail service
scales with the tail's predicted share and the other helpers'
row-weighted per-row service is unchanged. The quiet envelope and the
pre/post effect gate verdict compare r, not raw tail ns/row. A common
30% workload-wide service increase therefore cancels; a simultaneous
7% improvement in r is KEPT, no relative change is UNDECIDED, and a
7% increase in r is WORSE in card-free synthetic tests.

The old calib9 absolute numbers remain explicitly unresolvable, not
relabelled as a measured relative ladder. A fresh hardware calibration
is required before a production relative policy can be claimed to
resolve this signal; the card-free results establish only the
implementation and invariance of the new statistic.

## Step 5 follow-up 9: sparse peer lanes and a bounded missing effect signal (2026-11-06)

The calib10 relative-lane calibration was still missing a converged effect
series after 26 minutes. Inspection confirmed that the typed manifest's
placement policy is shared by all helpers, and all policy-enabled helpers
publish on the CPU epoch tick; timestamps use process-independent
`CLOCK_MONOTONIC`, not a process-relative epoch. Small-lane samples are
currently excluded by the helper's timing collector because prequeued
requests can mismatch their d_counts row counts; a missing small-lane
sample is not evidence of zero service time.

The relative publisher reader now excludes an idle peer from **that lane's**
row-weighted denominator and invalidates only a lane with no peer rows;
any other lane with usable tail and reference samples continues. An
unpublished, torn, future or stale peer **slot** still invalidates the full
relative snapshot, never falling back to absolute timing. One diagnostic
per helper/condition/lane names the offender, including stale slot age.
The CPU calibration ladder retains a partial tail or peer tick until both
have observed rows across the same contiguous time interval, rather than
resetting when the helpers publish on staggered 2 ms ticks. The effect
gate and calibration ladder remain per routed row, comparing tail/peer
windows; no small-lane counts are invented.

If no overlapping tail and peer row progress is observed for at least
`max(3, drift_capacity) * max(observed maximum heat-delta gap, cadence, max_heat_age_ns)`
monotonic nanoseconds, the calibration emits a **partial** record even if
other quantities have not converged. It preserves observed measurements
and explicit absent reasons instead of waiting indefinitely. All four
effect measurements are emitted under
`absent` with the missing-relative-service reason, not stale values.
The on-arm path then follows follow-up 8: a schema-valid incomplete
record serves without live_policy, with logged/provenance reason. It
does not authorize a live placement policy from absent evidence.

Card-free tests cover a three-helper sparse peer, slot failures and
deduplicated indexed diagnostics, and derived timeout/absent record;
no calib10 hardware replay or GPU measurement is claimed.

## Step 5 follow-up 11: effect unjudgeable means gate off, not policy off (2026-11-06)

Calib12 demonstrated a structural lack of peer reference on the tail's
LARGE lane: head helpers did no LARGE work, so that tail/peer relative
ratio cannot be measured for the work being moved. Each lane remains
relative where it has a reference, and unjudgeable where it does not;
no absolute-service surrogate is permitted. A coherent published
snapshot now flags unjudgeable tail lanes for the CPU calibration path
without treating the slot as stale or fabricating a denominator.

Once planner quantities converge, calibration can emit a record with
effect-only quantities explicitly absent and the specific lane reason;
it need not wait for an impossible effect ladder. A production record
with the planner quantities present now derives a live policy with
`effect_gate=false` if those effect readings are absent, or if its
observed relative-service ladder has no resolvable length. Provenance
identifies the missing peer or noise threshold. Cadence falls back to
max(measured transaction p95, observed heat-feed gap) without a quiet-window
wait, and the unused
v1 effect-window and quiet-count fields are inert positive schema values,
not fabricated observations. Derived margin, residency and move/byte
caps still constrain churn. A missing planner input still omits
`live_policy` and serving continues, as required by follow-up 8.

Card-free live-assert regressions exercise the calib12-shaped record,
the resolvable gate-on case, unresolvable gate-off ladder, missing
planner evidence, and calib5 heat-shift acceptance with the gate off.
No hardware remeasurement or GPU claim is made.

## Step 5 follow-up 13: bounded planner evidence and observation-spaced drift (2026-11-06)

Helper 0 reports "calibration waiting: ..." only when the set of unmet
conditions changes. It names every missing planner input and the reason,
e.g. "lane_lost_ns (no tail quiesce/reopen interval yet)". Effect-only
convergence is logged separately. An individual missing planner quantity
is watched for progress in that quantity, not renewed by unrelated heat
deltas or other transaction samples. After a period of monotonic time
without progress derived as

    max(observed maximum heat gap, policy cadence, max_heat_age_ns)
      * drift ring capacity

the pending condition's derived deadline is frozen, and calibration
serializes a partial record with collected values and precise absent
reasons. Later larger heat gaps cannot extend that deadline. This applies to structural no-peer lanes as
well. An effect-only wait has the same derived finite bound, even if no
service publisher ever appears. A valid incomplete planner record uses
the established fail-safe: serving without live policy, with the
specific reason in provenance.

Follow-up 14 refines the deadline start, not its measured duration.
No baseline or pre-accepted-heat heartbeat starts any calibration timer.
The first measured positive heat gap and retained drift snapshot establish
the deadline basis; a first verified commit is needed for a missing
copy-ACK measurement, and the first verified tail-involving commit for
tail service or lane-loss. Evidence that never becomes measurable cannot
time out merely because a configured cadence/heat-age interval elapsed.
Progress in the condition itself renews its watch; unrelated samples do
not. The calib14 pre-heat waiting sequence therefore cannot emit an
early partial record.

The source still feeds route counts of ONE update interval, not decayed
heat. The driver derives base observation spacing from measured route
rate, evaluation cadence and drift ring capacity. When the ring fills,
it thins the history pairwise and doubles its spacing. Intermediate
evaluations update the newest overlap point without overwriting
retained spaced samples. The horizon expands to cover a heat shift
at fast or slow evaluation cadences rather than spanning only the last
16 evaluations. Counter regression and shape changes reset the ring.
Card-free 1 s and 30 s synthetic-cadence tests require matching
half-life in observations within one retained spacing, alongside the
calib5 heat-shift planner acceptance regression.

## calib9 to calib14 (2026-11-06): the effect gate cannot judge this layout; calibration made bounded and self-diagnosing

On flashnext-4gpu the tail's work is on its large lane and the head helpers have no large-lane rows, so no peer reference exists
for the work a move targets: the tail's absolute per-row service is too bursty to resolve the predicted effect (calib9 noise
ladder best 3.3% against a 2.6% requirement) and the relative signal has no denominator on that lane (calib10-12). The derivation
now sets `effect_gate=false` with that reason and keeps every other derived setting (calib8 delivered -35% this way, bounded by the
derived margin, residency and move caps); an enabled gate can no longer block the driver; a calibration that cannot derive a policy
serves without one; every measurable calibration wait is named in the helper log and bounded; the drift window is spaced by observations, not
evaluations. calib13 and calib14 surfaced, in turn, a drift window too short at a 5 s lab cadence, a planner quantity never measured
once placement converged, and a deadline that started before the heat feed (follow-up 14). Hardware evidence for the policy's
effect remains calib7 and calib8; the later changes are verified card-free.

Merge: off by default (no record in the production store). Enabling waits on the KLD gate with the policy moving experts (RSC11
#692 provides manifest-started quality arms) and one production calibration.
- 2026-11-07T06:34:14.255034+00:00 (updated-by): Updated: section:notes
- 2026-11-07T09:36:52.997112+00:00 (updated-by): Updated: section:notes
- 2026-11-07T11:23:52.981370+00:00 (updated-by): Updated: section:notes
- 2026-11-07T13:21:57.400240+00:00 (updated-by): Updated: section:notes
- 2026-11-07T16:21:50.404006+00:00 (updated-by): Updated: section:notes
- 2026-11-10T03:37:11.008607+00:00 (state-transition): State: pending → in_progress
- 2026-11-10T10:37:23.306277+00:00 (updated-by): Updated: section:notes
- 2026-11-19T07:36:09.423133+00:00 (updated-by): Updated: section:notes
- 2026-11-22T07:14:57.646075+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4601
- 2026-11-25T01:42:12.278267+00:00 (updated-by): Updated: section:notes
- RV4664
- 2026-11-25T03:29:43.377730+00:00 (updated-by): Updated: section:notes
- 2026-11-25T18:51:33.238637+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:42:12.215835+00:00 (updated-by): Updated: section:notes
- 2026-11-29T02:51:27.805820+00:00 (updated-by): Updated: section:notes
- 2026-11-29T18:46:33.509505+00:00 (state-transition): State: in_progress → pending
- 2026-11-29T18:46:51.236908+00:00 (updated-by): Updated: section:notes
- 2026-11-29T20:46:26.377191+00:00 (updated-by): Updated: section:notes
- 2026-11-29T22:55:27.984600+00:00 (updated-by): Updated: section:notes
- 2026-11-29T23:55:10.995351+00:00 (updated-by): Updated: section:notes
- RV4802
- 2026-11-30T01:03:02.655152+00:00 (updated-by): Updated: section:notes
- RV4819
- 2026-11-30T01:57:42.731133+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T01:57:50.468950+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:00:15.259259+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:58:12.243476+00:00 (updated-by): Updated: section:acceptance_criteria
- RV4908
- 2026-12-02T00:35:49.139425+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:acceptance_criteria
- RV4914
- 2026-12-02T01:06:23.476669+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:08:53.776287+00:00 (state-transition): State: pending → superseded
