---
id: RHP04
order: 12
plan: patching-radiance-heat-placement
state: superseded
created-at: '2026-10-15T01:35:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P0
work: L
---

# Placement policy: stage 1 heat/bottleneck balancing, stage 3 calibrated critical-path solver

## Description

One placement policy in two milestones, both producing complete validated owner maps applied only through RHP11/RHP06 epochs. Stage 1 (with RHP06/RHP11): make worker_heat.h's propose() produce useful live moves from RHP02 heat with today's inputs. Today it only moves when the destination's scalar cost is strictly lower, so with equal costs it never moves, and it has single moves only. Stage 3 (after RHP09): replace the scalar Device::cost with calibrated cost curves and minimise each layer's predicted critical path for a weighted decode/prefill mix under global VRAM budgets.

## Steps

1. Define per-`(layer,expert)` owner candidates and strict eligibility from `rad0002` **runtime slot map** and `R3_MOE_WORKER_SKIP_OWNED`, protected BF16 experts, MTP layers, `min/max_rows`, full-width/TP geometry, input/output precision and exact helper source file availability. Never propose a helper assignment for an unsupported layer, expert encoding, or step-size fallback.
2. Consume phase-tagged prefill and decode route counts (RHP02); compute rolling/decayed heat and uncertainty with coverage min/age requirements. Separate active tokens per expert per phase, fraction of steps selecting it and distinct expert reads; raw counts alone do not reflect GEMM/reload cost.
3. Calibrate per-device curves from existing `--profile-ops` and helper per-stage timings (`RAD02/RAD05/RAD06`): local R9700 GEMM + host-pool miss, gfx1100 small-lane GEMV, large-lane grouped GEMM, publish/stage/add/fence, VRAM pressure. Include overlapping local and remote work, helper skew, p95 layer wait and transfer costs. Freeze curve version/provenance.
4. Create a deterministic budget-constrained offline optimiser producing a *whole ownership map*: respect helper VRAM limits, engine host+VRAM weights, whole expert bytes, protected/local nonmovable weights; preserve disjoint helper ownership. Compare predicted layer critical path and total request latency; favour low churn and low transfer cost. Explicit `no-change` outcome.
5. Shadow-run candidate calculations on a background CPU task on *copies* of bounded snapshots. No GPU work, blocking hooks, file writes or map mutation in routing/dispatch. Record recommendation and residual ranking error, never apply. Test representative prefill-heavy, decode-heavy, mixed and shifted distributions.
6. Bench existing static heat-based layout versus offline plan with restart/manual ownership selection in balanced ABBA; report calibration error, p50/p95 wait, prefill, decode, MTP accepted tokens, KL, GPU memory and bytes transferred. Gate deployment on real advantage beyond run-to-run variance.

## Detailed Solution & Technical Design

Stage 1: per-(helper, layer) heat load L_h,l = sum of heat of owned experts; score a candidate by the reduction in the per-layer maximum weighted load beyond a deterministic margin; add bounded 2-way swaps as one atomic transaction; respect eligibility, protected experts, budgets, per-layer caps, minimum residency and the move budget; no_change is a normal outcome; static relative-cost factors only as initial weights. One controller fed by interval deltas of coherent RHP02 snapshots. Initial controls (RHP07): evaluate every 5 min, >=1,000 requests or equivalent observation, >=10% heuristic improvement, <=8 experts and <=256 MiB a transaction, one transaction at a time, 30 min minimum residency and failure cooldown; automatic activation off until stage 1 validation passes, then on. Stage 3: deterministic greedy construction from the active map, critical-path relief on the worst weighted layer/phase scenarios, bounded local search (single moves, pair swaps, small bundles) with per-layer aggregates and a global capacity ledger; objective sum over scenarios of predicted layer critical path + movement and uncertainty penalties; scenarios 1/3/6-stream decode, 128-256-row short prefill, 2048-row long prefill; guards e.g. <=2% predicted decode and <=5% TTFT regression for a mixed workload; the tail may own zero experts if that is best; solve budget 1-3 s, cap 10 s; exact oracle on small synthetic models to check the heuristic.

## Code Samples & Guidance



## Files

`engines/radiance/components/libr3/worker/` or a dedicated adjacent policy source with card-free tests; experiment runner `tools/lab/radiance/`; `engines/radiance/components/libr3/component.toml` for experimental default-off knobs; `docs/evidence/` for reports. Reuse RHP02 hook and RHP03 snapshots.

## Validation

Stage 1: card-free determinism, zero/stale heat, equal-cost balancing, per-layer caps, full devices, move and swap, protected experts, hard overflow, tie-breaking, move budget, no duplicate/incomplete owners; exhaustive oracle on a small synthetic model. Stage 3: held-out layer critical-path prediction within 10% p50 / 20% p95 (RHP09), offline gain over static placement on replayed traces, then RHP12 A/Bs.

## Effort & Risk

High: cold experts may incur disproportionately expensive gfx11 prefill kernels; route frequency alone may bias allocation to the wrong helper. Predictions are provisional until independent served A/B.

## Standards

- Source of truth: pinned standalone Radiance 1.3.0 `89cee7ce414486c717aa2085c99e1f522e4c0ea6`; BigCherry `engines/radiance/`. Engine edits MUST be packaged as `engines/radiance/patches/radNNNN_*/{patch.py,patch.toml,SUMMARY.md}` with code-line anchors (patcher strips comments), tests with pinned blobs; helper policy lives in `libr3moe`. Re-check patch IDs before allocation.
- Follow `engines/radiance/recipes.toml` and `components/libr3/component.toml`; runtime profiles set ONLY non-defaults. Use existing BigCherry quality/ABBA/campaign/evidence facilities; no parallel scheduler, telemetry backend, loader, or compatibility alias. Disabled behaviour byte/quality/performance equivalent.
- Related active work: `RAD02` (R9700 trunk + 2 XTX helpers), `RAD03` (GPU mailbox), `RAD06` (prefill MoE), `RAD09` (merge/reconcile helper and rad0002). Integration depends on verified `RAD09` baseline. Do not overwrite another agent's branch or modify a shared patch without merging latest main.

## Acceptance Criteria

Stage 1: valid non-trivial moves when heat drifts, no_change when stable, never an invalid map. Stage 3: applied only when the predicted gain's lower bound is above zero; measured gain beyond paired noise on RHP12 probes with no gate regression.

## Notes

Depends on RHP02–03; no automatic activation before RHP05.

Plan source: GPT staged plan 2026-11-01. The worker_heat.h header ("nothing here changes a live ownership map") is what stage 1 changes.



MEASURED 2026-11-04: what placement fit is worth (restart-based upper bound for live placement). Production layout flashnext-4gpu, radiance v1.16.0 main build, fresh server per arm, 2 GiB host KV tier, cold prompts, no prefix-cache hits. Cold prefill, tokens/s: stream-bench FILLER text (about 45K tokens per prompt) with the default placement (flashnext-mixed.hot-first, fitted to code + documentation): 2,316 2,347 2,372 2,358 2,349 2,338 (mean about 2,347). The same text after recording the route heat on it, inverting it with heat-invert.py and restarting with --heat: 3,593 3,812 3,770 (mean about 3,725, +59%) on three NEW filler prompts. DOCUMENTATION text (about 48K tokens): default placement 3,685 3,810 3,753 (mean about 3,749, matching the recorded 3,837 for that text); on the filler-fitted placement 2,509 2,681 2,500 (mean about 2,563, -32%). Decode barely moves: 6-stream engine decode 328.2 -> 338.0 tok/s (+3%). Conclusion: for prefill, a static placement is worth about +-1.5x depending on how well its heat matches the workload; the run-to-run spread is under 3%. A live loop that follows the workload can recover the mismatch loss without a restart, so slice H (policy-driven live placement) has a large measured prize on shifted workloads. Not yet measured: a mixed workload (the best static compromise versus a live loop), the transition cost of the moves themselves (forced swaps cost about +4% decode while 1,000 swaps ran), and how fast heat must be followed. Also found: prefill numbers are only comparable for the same prompt text; the RAD46 and v1.14-vs-v1.16 comparisons above used the filler text (RAD46 costs about 2%, the pin bump cost nothing).



LIVE STAGE-1 POLICY, FIRST HARDWARE RESULTS 2026-11-04 (PR 597, slice H; production layout flashnext-4gpu, v1.16.0 build with the driver, 2 GiB host KV tier, cold prompts, experiment settings not calibrated). Start from the default code+docs placement. (1) Filler text, policy off: 2,291-2,314 tok/s flat. (2) Equal device costs 1,1,1 and margin 0.10: one transaction of 64 experts, prefill 2,206 -> about 1,900 (-17%): the policy balanced load onto the 3.8x slower 6900 XT tail. (3) Costs derived from the helpers' measured large-lane stage times (3,278 / 3,504 / 12,484 us per request, normalised 1 : 1.07 : 3.81) and margin 0.10: one transaction, 2,189 -> 2,520-2,595 (+11-13%), then stalls on the margin ('no_improvement_or_margin'). (4) Derived costs and margin 0.005: 18 transactions, 0 aborts, 674 MB (about 260 experts), 19 s total transition (max 1.8 s); prefill 2,392 -> plateau about 2,820 (+22.6%) after about 9 prompts; decode 24.8 ms/step (1 stream) and 45.9 ms/step (6 streams) against 24.6 and 47.4-48.4 for the control. Static filler-fitted placement reaches 3,725, so the loop recovers about 36% of that gain. (5) WORKLOAD SHIFT: after adapting to filler, documentation prompts run 3,731 3,634 3,550 3,252 3,058 2,859 2,988 2,905 2,882 3,003 tok/s: the first is near the default placement's 3,749, then prefill FALLS 20-25% below it as the loop adapts to docs heat (42 transactions, 5.7 GB moved, 0 aborts), decode unaffected. Conclusions: (a) the cost model decides help versus harm: costs must come from measurement (RHP16), never 1,1,1; (b) the stage-1 objective (per-layer peak weighted helper load, margin on the global peak) is too weak a proxy for prefill throughput: it helps when the placement is far from the workload and hurts when the placement was already near-optimal, because it ignores the engine-local/helper split and the true critical path, and it has no feedback; (c) NEXT: a measured-effect gate (commit a batch, measure engine step time or prefill rate over the next window against the pre-move window, move back on a regression beyond the measured noise floor) and the stage-3 critical-path objective with calibrated curves; (d) the transition cost itself is small (about 1-2 s per transaction, decode within 3% while moving). Never enable by default until (c) is done.



STAGE-1 POLICY: FURTHER FINDINGS AND THE NEXT DESIGN 2026-11-04. (a) Placement-dependent numerics: with the policy off a static placement reproduces its own greedy output exactly (0 of 8 prompts differ between two server starts), but ANY placement change shifts greedy text early on every prompt: default vs the filler-fitted static placement 8 of 8 differ at characters 0-79; default before vs after the live policy's moves 8 of 8 at characters 0-39. So the divergence is a property of which card computes an expert and in what order partial outputs are summed, not of the policy, and text identity is the wrong gate for placement changes. The gate is distribution distance: KLD and top-1 against the BF16 reference. (b) KLD gate with the policy active (3 arms, same build and reference, 8,240 positions): engine-only control mean 0.0678 / p99.9 2.376 / top-1 88.57%; static helper layout -0.0032 / -0.131 / -0.07 pt; static layout plus live policy identical to the static twin on every statistic. Caveat: the policy committed only one transaction during the short scoring, so heavy churn is covered by the earlier 1,000-forced-swap gate, not by this one. (c) Re-run of the workload shift on the build with the review fixes (B1/B2/S1-S5): identical behaviour (filler 2,291 -> about 2,820, +20%; documentation after adapting 3,656 -> 2,786-2,973, still 20-25% below the 3,749 default; 43 transactions, 5.6 GB, 0 aborts; decode 25.0 and 46.7 ms/step; no_live_feed=0). The fixes closed correctness gaps at the proposal boundary without changing the policy's objective. (d) WHY THE OBJECTIVE IS THE WRONG HALF: the static placement that reached 3,725 tok/s on filler differs from the default in two ways - the split of the cold set across the three helpers (head/tail by heat) and WHICH EXPERTS THE R9700 HOLDS IN ITS OWN VRAM. The live policy moves experts only between helpers; the engine-local set is fixed for it (the engine's own HeatEngine adapts it, slowly and independently), so part of the static gain is outside the loop's reach, and the stage-1 objective (per-layer peak weighted helper load, margin on the global peak) can lower the helper-side score while worsening real step time. (e) NEXT DESIGN (slice J, after the measured-effect gate of slice I): stop inventing a balancing objective. Take the STATIC PLACER'S OWN plan (the heat-ranked head/tail split with the launch budgets and shares, worker_share::plan_tail, the algorithm that produced the +59%) applied to the live decayed heat as the TARGET owner map, diff it against the current map, order the moves by heat delta, and apply them in bounded transactions (max moves/bytes per transaction from measurement), each judged by the measured-effect gate and reverted on a regression beyond the noise floor. This converges toward a placement already known to be good for the workload rather than toward the output of a new heuristic, uses no per-device cost vector (the static placer's head/tail ordering already encodes card speed), and makes the helper-only limitation explicit; coordinating with the engine-local set (the engine's tier, RHP05-07 and the radiance HeatEngine) is a separate item. Success test: the same workload-shift run (8 filler prompts, then 10 documentation prompts) - filler should approach 3,700 and documentation should return to about 3,750, never below the default.



2026-11-20 current-scope clarification (RV4243): consume only RHP09 calibration accepted for the exact current source/ABI, layout and device identity. The live runtime owner map and RHP11 epoch remain authoritative; optimize exposed critical path plus move cost and uncertainty separately for decode/prefill. RHP07 owns stability, RHP13 unified residency, and RHP22 forced-churn quality. No separate Strata cache or calibration service.

Superseded 2026-11-29: stage-1 heat placement and live target maps were delivered; the remaining cost-model work is noted in RHP09, with gates in RHP12 and allocator consolidation in RHP13. No second placement policy.

## Implementation-grade notes (2026-10-15)

### Objective and constraints

Let `r[l,e,p]` be routed rows or demand estimate for phase `p` (prefill/decode). For each layer and device `d`, predict `T[l,p,d]` using measured kernel curves (startup + fixed per-expert weight read + variable rows/tiles + mailbox/merge + possible host-pool misses). Minimise

```text
J(owners) = sum_phase demand_weight[phase]
              * sum_layer max_device(T[layer, phase, device])
          + relocation_penalty(owners,current)
          + uncertainty_penalty(coverage,fit_error)
```

Do **not** sum concurrent engine+helper work as serial time. Model communication on critical path including helper wait, and count a remote expert only once per layer where applicable. For mixed steps, qualify independent curves rather than interpolating unobserved tensor shapes.

Hard constraints: each `(layer,global_expert)` assigned exactly once; `allowed_owners` derives from runtime protected expert map, output semantics, `RAD_MOE_REMOTE_MIN/MAX_ROWS`, source weight location and GPU ISA; per-device resident byte <= measured safe budget including launch scratch, KV/headroom, helper kernels and shadow-transfer workspace; rank parity and top-k routing identity unchanged. `R3_MOE_WORKER_SKIP_OWNED` means a local candidate may need restart reload; no illusion that a bitmap change is free.

### Calibration data and sampling

Record per-layer actual selected expert IDs/rows, per-device active routes, top-k count, per-expert nonzero token rows, hist coverage and duplicate count, occupancy, GEMM shape and padded tile size, helper stage latency (route/publish/gate_up/quant/down/merge), engine local MoE time and time waiting on helper. Cross-link each curve to engine build SHA, libr3 package digest, GPU UUID, ROCm version, model and numerical mode. Fit simple piecewise monotone upper envelopes by phase/shape/device (not high-dimensional ML), with conservative p95 prediction error. If too few samples for a bucket, refuse automatic change.

### Bounded production policy versus oracle

The included `heat_mock.mjs::Planner` enumerates single moves and 2-way swaps on **small synthetic models only** to serve as a correctness oracle. Real Flash-Next has tens of thousands of expert units: use a bounded, stable, deterministic candidate shortlist by `heat * expected net ms` and per-layer helper imbalance, then limited pair or slot-preserving swaps with strict time budget. Stop after no positive marginal improvement, hitting max swaps, or planner budget. Never enumerate O(N²) swaps in the production dispatch path.

### Replay and acceptance matrix

Cold startup profile vs hot-ranked static ownership vs RHP04 recommended; compare same model prompts and routing windows in prefill-only, decode-only, mixed, MTP verify, protected layers and decode helper-disabled. Replay phase-shift mid-run: prefill-heavy to decode-heavy, alternated and uniform. Report predicted/actual total and p95 layer waits, operator estimate error, bytes loaded, churn, source heat coverage, KLD/top-1 and speed ABBA. Proposed 5% predicted threshold is a search parameter; production gate is independent measured benefit with a confidence interval and no material quality regression.

## Revised 2026-10-31 (GPT review of the plan against radiance 1.14.0 and RAD23; source claims checked)

Produce a deterministic whole-map ownership proposal for the current R9700 + gfx1100 + gfx1030 topology in shadow mode, compared with weighted round robin (R3_MOE_WORKER_SHARES) and plan_tail. Seed: worker_heat.h (decayed Heat, greedy hysteresis planner, delta) in this slice; the full optimiser is the per-layer critical path (max over helpers, not sum), not per-route cost.

Steps:
1. Reuse worker_owners.h::select_owned eligibility and exact laid-out sizes; protected and unsupported experts are fixed.
2. Consume decayed heat with explicit coverage and confidence.
3. Calibrate per-helper compute, transfer, queue and synchronisation costs, including the gfx1030 few-rows and grouped-GEMM regimes (RHP09).
4. Minimise predicted per-layer completion subject to budgets and disjoint ownership; add a bounded swap search (a full faster device cannot take an expert without giving one up), movement cost, minimum predicted gain, hysteresis, move cap.
5. Shadow runs against static layouts with ABBA replay and matched MTP work.

Validation: Exact static-tail reproduction (static_tail is plan_tail), deterministic ties, zero-budget helpers, mixed expert sizes, per-layer max-not-sum objective, insufficient-coverage rejection, calibration error, quality comparison.

## Slice I hardware result (2026-11-04): the effect gate does not stop the post-shift loss

Run policy-live-6: slice I build, EFFECT_GATE=1 (window 32 samples per lane class, 3 quiet-window pairs, noise multiplier 3.0, revert blacklist 600 s; experiment values, not calibrated), Flash-Next (Qwen3.8 MoE) on four GPUs, layout flashnext-4gpu, eight 27k-token filler prefills then ten ~50k-token docs prefills, same sequence as policy-live-5 (gate off).

| | gate off (policy-live-5) | gate on (policy-live-6) |
|---|---|---|
| filler TTFT, 27k tokens, prefill 1 -> 8 | 19.5 s -> 16.3 s | 19.1 s -> 16.1 s |
| docs prefill 1 -> 10 | 3,656 -> 2,973 tok/s | 3,695 -> 2,994 tok/s |

- The gain on the filler workload is unchanged by the gate (about 17%).
- The loss after the workload shift is unchanged too: docs prefill ends about 20% under its start, and below the 3,749 tok/s default placement.
- The gate did act: three moves were judged measured-worse and blacklisted (learned entries, reason measured-worse). It judges helper-0 lane service rate in quiet windows, which does not see the prefill throughput lost when the heat that justified the moves is no longer the traffic.
- Conclusion: slice I stays opt-in experimental and is not evidence that the policy is safe by default. The remaining loss needs the slice J objective (target-map: score the placement against the current traffic, not the per-move lane rate).

## Slice J implemented (2026-11-04): the live plan is the static placer's plan for the live heat

`heat::propose(input, head_shares)` replaces the stage-1 balancing objective. The target owner map is `worker_share::plan_tail` over the helper-owned experts ranked by live decayed heat (hottest first, ties by index), with the launch's `R3_MOE_WORKER_SHARES` and the helpers' budgets. The diff against the current map is applied hottest first in whole groups: a move that overflows its destination at the end of the transaction pulls in the coldest move out of that destination, and so on along the chain, so budgets hold at the one atomic epoch; a group that does not fit `max_moves` / `max_moved_bytes` is skipped whole. The plan's score is the share of helper-owned heat on the tail helper (lower is closer to the static plan); `margin` is the fractional improvement of that share. The static layout of its own heat is a fixed point (no proposals).

Removed with the objective: the per-device cost vector and the per-layer cap (`R3_MOE_POLICY_DEVICE_COSTS`, `R3_MOE_POLICY_LAYER_CAPS`, `Device::cost`, `Device::layer_cap`, `Input::layer`), and the exhaustive oracle that checked it. Unit tests cover the fixed point, convergence to `plan_tail`, atomic groups and chains through three full helpers, move and byte caps, unmovable experts, gates, and an independent oracle in the epoch test. Not yet measured on hardware: the success test is the same workload-shift run as slice H and I (8 filler prompts, then 10 documentation prompts): filler should approach 3,700 and documentation should return to about 3,750, never below the default.

Known limit by design: moves between the two head helpers do not change the tail's heat share, so head-to-head balance is only corrected as part of groups that also improve the tail; the measured-effect gate of slice I judges each transaction.

## Slice J hardware result (2026-11-04): the post-shift loss is gone

Run policy-live-7, same workload and settings as policy-live-5 (slice H) and policy-live-6 (slice I): Flash-Next on four GPUs (`flashnext-4gpu`), eight 27k-token filler prefills then ten ~50k-token documentation prefills, effect gate on (experiment values, not calibrated).

| | slice H, gate off | slice I, gate on | slice J (target map), gate on |
|---|---|---|---|
| filler TTFT, prefill 1 to 8 | 19.5 to 16.3 s | 19.1 to 16.1 s | 19.2 to 13.4 s |
| documentation prefill, 1 to 10 | 3,656 to 2,973 tok/s | 3,695 to 2,994 tok/s | 3,702 to 3,687 tok/s |

- Filler improves 30% (19.2 to 13.4 s) against 19% for the stage-1 objective, and documentation stays flat across the ten prompts (3,702 to 3,687, within 0.5%) where stage 1 lost 19-20%. Documentation ends 2% under the 3,749 tok/s default placement, not 20-25% under; filler did not reach the static placement's 3,725 tok/s equivalent (its TTFT is the better figure to compare, 13.4 s).
- The measured-effect gate still blacklisted three moves as measured-worse.
- Decode after the run: 109.6 tok/s at one stream, 248.9 at six (the same prompts were not decoded in the earlier runs, so no decode comparison is made).
- KLD/top-1 against BF16, 8,240 positions, same build and reference. Tail placement with the policy on committed no transaction during the short scoring and is identical to its static twin (mean 0.0646, p99.9 2.245, top-1 88.50%; engine-only control 0.0678 / 2.376 / 88.57%), so it shows only that the static layout is sound. The churn gate starts from round-robin placement and runs the policy at a 1 s cadence with the effect gate off: 15 transactions committed, 4.87 GB moved, 0 aborted; static round-robin mean 0.0602 / p99.9 2.221 / top-1 88.69%, with the policy 0.0613 / 1.695 / 88.51%: +0.001 mean and -0.18 points top-1 against the twin, inside the gate (+0.02, 1.0 points). One run each.
- Not yet shown: churn together with the effect gate on, and repeat runs.

## Slice J repeat and reverse shift (2026-11-05)

Merged build with the live policy on and the effect gate on (the same experiment values as the first slice J run, not calibrated), Flash-Next on four GPUs (`flashnext-4gpu`), eight 27K-token filler prefills and ten ~50K-token documentation prefills in each order, then decode at 1 and 6 streams; policy-live-8, one run of each order.

| Run | Filler TTFT, prefill 1 to 8 | Documentation prefill, 1 to 10 | Transactions | Moved | Aborts |
|---|---|---|---:|---:|---:|
| first run (2026-11-04), filler then docs | 19.2 to 13.4 s | 3,702 to 3,687 tok/s | n/a | n/a | n/a |
| repeat, filler then docs | 19.1 to 13.3 s | 3,701 to 3,663 tok/s | 8 | 2.6 GB | 0 |
| reverse, docs then filler | 18.6 to 13.3 s | 3,519 to 3,645 tok/s | 9 | 2.9 GB | 0 |

- The repeat reproduces the first run: filler converges to 13.3 s, documentation stays within 1.2% of its start (the stage-1 objective lost 19-20% in the same order).
- The reverse order adapts the other way: documentation holds 3,630 to 3,690 tok/s from its second prompt (the first, cold, is 3,519), then the filler converges to the same 13.3 s the forward order ends at, so the final filler speed does not depend on which workload came first.
- Decode after either order: 114.6 tok/s at one stream and 248 to 251 at six (step 24.8 ms and 46.5 to 47.2 ms; 3.3 draft tokens a step at one stream), the same step times as the policy-off parity run of the same layout, so the policy costs no decode step time.
- The effect gate was on throughout; the transaction counters show 8 and 9 committed and none aborted.
- Not shown: churn together with the gate beyond these two orders, a workload that never settles (alternating prompts), and settings calibrated from measurement rather than the experiment values.

## Change Log

- 2026-11-01T22:51:22.513641+00:00 (updated-by): Updated: section:title, order=12, priority='P0', section:description, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes

## Ledger-events

- chg_20261101_225732_planning-a-staged-roadmap-for_4092
- 2026-11-01T22:57:35.857193+00:00 (updated-by): Updated: section:ledger-events
- chg_20261102_022722_groundwork-for-live-expert-pla_5619
- 2026-11-02T02:27:34.555558+00:00 (updated-by): Updated: section:ledger-events
- chg_20261104_115252_groundwork-for-moving-hot-expe_1653
- 2026-11-04T11:52:56.238098+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T13:20:59.621024+00:00 (updated-by): Updated: section:notes
- chg_20261104_132107_measured-that-matching-expert_1370
- 2026-11-04T13:21:11.445572+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T15:19:25.517005+00:00 (updated-by): Updated: section:notes
- chg_20261104_151929_the-first-live-test-of-automat_6614
- 2026-11-04T15:19:33.501744+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T16:36:49.024917+00:00 (updated-by): Updated: section:notes
- chg_20261104_163653_recorded-why-the-first-automat_1569
- 2026-11-04T16:36:57.133298+00:00 (updated-by): Updated: section:ledger-events
- chg_20261104_205414_live-expert-placement-now-hold_8315
- 2026-11-04T20:54:20.931133+00:00 (updated-by): Updated: section:ledger-events
- chg_20261105_011757_the-live-expert-placement-poli_4015
- 2026-11-05T01:18:01.236336+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-10T03:37:06.845356+00:00 (state-transition): State: pending → in_progress

## Reviews

- RV4243
- 2026-11-20T02:31:52.428376+00:00 (updated-by): Updated: section:notes
- 2026-11-29T00:58:28.310856+00:00 (updated-by): Updated: section:notes
- 2026-11-29T00:59:12.709595+00:00 (state-transition): State: in_progress → superseded
