---
id: RHP01
order: 1
plan: patching-radiance-heat-placement
state: deferred
created-at: '2026-10-15T01:35:00+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P3
work: M
---

# Routing histogram coverage and tail-heat parity on existing sources

## Description

Radiance already asynchronously records each MoE router's `expert_count`, but `core/engine.cpp::tiering_dispatch` explicitly reports that ~2% of layer histograms were credited in one 2,048-token long-prefill experiment because the CPU ran ahead of GPU completion. Determine whether the uncredited reports are delayed then consumed or overwritten in the bank ring. Do **not** add a second GPU counter or force stream waits to make heat fresh. Preserve existing `HeatEngine` accounting and semantics.

## Steps

1. Pin baseline, inspect `core/runtime/ctx.cpp::{route_report_impl,route_flush,next_histogram,mark_credited,last_histogram_reports}`, `core/runtime/ctx.h` route ring and `core/engine.cpp::tiering_dispatch`; map bank lifecycle across trunk, MTP draft and mixed steps. Inspect `HeatEngine::enabled` for all-VRAM/remote-unplaced models; distinguish heat disabled from histogram absent.
2. Add **diagnostics to the existing producer/consumer**, not another route collector: reports produced, completed, credited, overwritten, still in flight, weighted pass count, oldest-uncredited age, phase (prefill/decode/mixed), source step. No read of unlanded data or false credit on duplicate/recycled banks.
3. Reproduce 2K, 4K and 8K prefill / 64-token verification / decode, with host enqueue ahead, asynchronous DMA late, ring wrap and shutdown; bound overrun. Test event/query ordering; do not block compute/host per layer.
4. If samples are lost, implement a bounded lossless-or-accounted scheme at the existing `route_flush`/drain seam: retired-bank staging queue, later draining, overflow counted and explicit backpressure **only if necessary and measured**. Do not retain every token/route forever. Preserve original order and `reports` weight for HeatEngine decay. Define shutdown drain without indefinite GPU wait.
5. Validate a synthetic oracle using exact per-layer counts for prefill/decode/MTP against the existing BigCherry diagnostic histogram on dev. Record coverage rather than claim always complete if capacity is insufficient.

## Detailed Solution & Technical Design

The GPU already produces per-layer integer `expert_count` and `route_flush()` transfers banked contiguous rows to pinned host storage. Host later calls `Ctx::next_histogram(...)` and `HeatEngine::observe(..., reports)`. A 30-minute ownership policy tolerates stale heat; exact one-time accounting and bounded memory are more important than freshness. Run the old diagnostic `R3_MOE_WORKER_HISTOGRAM` only as a **temporary parity oracle**. Test that a bank cannot be overwritten while logically uncredited without an explicit loss counter; the correct fix may be retirement accounting, a larger ring or a deferred queue, determined from measurement.

Reuse native xstats.h and credited observation boundary in Engine::tiering_dispatch/Ctx; RV4904 specifies source mapping, protected and remote IDs, phase/report coverage, bounded stream, diagnostic parity and retirement gates. Never duplicate GPU observation producer.

## Code Samples & Guidance



## Files

Pinned upstream `core/runtime/ctx.{h,cpp}`, `core/engine{,_priv}.h/.cpp`, `core/place/heat.{h,cpp}`; radiance patch package to be allocated under `engines/radiance/patches/`; `tools/tests/patch/test_radiance_patch_packages.py`; `tools/lab/radiance/` diagnostics.

## Validation

Card-free deterministic tests for same-step multi-pass, missed/late events, ring overwrite, output ordering, reconnect/restart, all-VRAM static mode, deterministic mode and overflow counters. Hardware: no new per-router H2D/D2H; no mandatory device/stream synchronisation; histogram coverage and lag by phase measured; existing output/KLD unchanged; A/B throughput no meaningful regression.

Compare pre-mask ordered route recording to native aggregate counts, deduplicate mirrored TP ranks; assert loss and stale coverage disable movement, zero added GPU transfers/events/stores.

## Effort & Risk

Risk: a lossless drain may require bounded backpressure under unlimited CPU run-ahead. Explicitly account for unavoidable losses; never make an unbounded queue or silently block decode.

## Standards

- Source of truth: pinned standalone Radiance 1.3.0 `89cee7ce414486c717aa2085c99e1f522e4c0ea6`; BigCherry `engines/radiance/`. Engine edits MUST be packaged as `engines/radiance/patches/radNNNN_*/{patch.py,patch.toml,SUMMARY.md}` with code-line anchors (patcher strips comments), tests with pinned blobs; helper policy lives in `libr3moe`. Re-check patch IDs before allocation.
- Follow `engines/radiance/recipes.toml` and `components/libr3/component.toml`; runtime profiles set ONLY non-defaults. Use existing BigCherry quality/ABBA/campaign/evidence facilities; no parallel scheduler, telemetry backend, loader, or compatibility alias. Disabled behaviour byte/quality/performance equivalent.
- Related active work: `RAD02` (R9700 trunk + 2 XTX helpers), `RAD03` (GPU mailbox), `RAD06` (prefill MoE), `RAD09` (merge/reconcile helper and rad0002). Integration depends on verified `RAD09` baseline. Do not overwrite another agent's branch or modify a shared patch without merging latest main.

RV4934: original 1.3.0 source pin/anchors and old RAD09 dependency are historical, not active implementation targets. Use exact current approved 2.4.1 installed/candidate composition (installed slice 0f1438dc763c1b404af4b7a05baeddba reviewed); record ABI, model, build and patch identity. Recheck native credited report lifecycle and compare pre-mask route oracle including protected/remote IDs, no new collector. RUM17 per-model/role admission applies to new cells, not existing Flash-Next source diagnosis.

## Acceptance Criteria

- Diagnose the reported >98% uncredited prefill case using timestamps/counters, distinguishing pending, credited and dropped. Reconcile issued = credited + overwritten + pending per rank/phase after finite drain; completed is a status subset. Credit once, in order, with reports weights exactly once.
- Representative 7K/32K prefill reaches >=99% completed-report coverage after drain, or measured justified bounded loss with automatic moves disabled (RHP09). Reuse compatible 2K/4K/131K evidence; explicitly account for 8K OOM, actual 64-row verification and applicable non-mirrored rank coverage.
- Transferred RHP08: compare coherent engine/route oracle and helper histogram for the SAME remote-admitted passes, model, rank, step/window, layer, expert IDs, ownership epoch or frozen map, phase and MTP multiplicity. Verify per-layer/expert counts and actual tail-owned subset on held-out cold/document/long-context workloads; explain static-profile bias and any unmatched domains. Unaligned totals are not parity.
- Retain current live HistogramFileSource, no duplicate production GPU collector, observer revival or forced GPU waits. No output/quality or paired throughput regression; RHP09 owns cost and RHP12 regression.

Transferred RHP03: bounded phase/rank observed/credited/dropped/pending/age and route-share metrics, local VRAM hit and helper request counts where available. Reconcile with matched HeatEngine and transform traces. Test status reads during load, stop and epoch change; no per-expert metric labels, per-request polling or extra GPU waits. Disabled path identical. RHP11 owns generation snapshots; RHP09 owns policy effect state.

## Notes

P0 prerequisite for reusing Radiance heat as the remote ownership oracle. RHP02 must not remove the BigCherry collection diagnostic until this gate passes.



MEASURED 2026-11-04 (production layout flashnext-4gpu: R9700 engine, two 7900 XTX head helpers, 6900 XT tail; radiance v1.16.0 with the rad0010 routing-evidence diagnostic, RAD_ROUTING_EVIDENCE=1; chunk 2048, prefix cache 2 GiB). Workloads: 4 single-stream decodes, one 6-stream soak (2048-token prompts), three 8K prefills (about 13.6K tokens each), one 32K prefill (about 54K tokens, 27 prefill steps) and four concurrent 8K prefills. Result, rank 0 counters at teardown: prefill issued 3696, credited 3696, overwritten 0; decode issued 26736, credited 26640, pending 96 (the in-flight tail at shutdown); mixed 960 of 960; draft 590 of 591 (pending 1); upstream_dropped 0, stale/duplicate/order rejects 0, counter overflow 0; histogram credit delay p50 1 step, p95 2 steps. So in this regime the existing asynchronous histogram path is complete: nothing was overwritten, and the bank ring (32 banks) is never close to being outrun. Cost of the diagnostics when on: 1-stream decode 24.58 ms/step against the usual 24.6 (no measurable cost); prefill about 2,300-2,400 tokens/s over the 8K and 32K prompts. Limits of this result: one chunk size (2048); rank 0 only; the 4096 and 8192 chunk sizes and a real 64-row verification batch from the plan are not yet exercised; the earlier note of about 2% of layer histograms credited in a long-prefill experiment came from a different regime (more host run-ahead), so it is not refuted, only not reproduced here. The code reading (pinned ctx.cpp route_report_impl) shows an uncredited bank CAN be recycled under enough run-ahead, so the remaining question is how much run-ahead the production layouts allow. Consequence for the plan: the placement policy (RHP02/04) may rely on the existing histogram feed in this regime, with the rad0010 counters kept as an on-demand coverage check; step 4 (lossless staging) stays deferred unless a heavier regime shows loss.

2026-11-30 controlling scope, RV4789: RHP08 residual transfers here, not a hardware pass. RHP02 observer deprecated, rad0039 archived; prior references to its slices or RHP04 are historical, not dependencies. Current mailbox_publish_kernel counts remote-admitted passes into pinned host histogram and r3_moe_worker.cpp uses rank0 HistogramFileSource; engine HeatEngine counters cover a broader domain. Keep sources distinct and live file input intact. Later 2026-11-11 hardware table supersedes earlier 2K-only premise: 2K/4K/131K index wrap no lost/overwritten banks; 8K OOM; actual 64-row verification and applicable rank coverage remain unproven. Use existing diagnostic/replay, not a separate tail collector campaign.

2026-11-30 RV4820: RHP03 coverage telemetry transfers here; RHP11 owns coherent generation/snapshot, RHP16 decision state. Preserve live collector and matched-domain parity.

2026-11-30 RV4861: absorbs VTP45 step5. rad0043_expert_stats_protected remains diagnostic-only (recipe rad0043-diagnostic; v1.17 receipt 1,998,240 counted selections). Revalidate exact current protected-expert counts and tensor labels used by expert-profile before lightweight promotion through MEN17; remove obsolete RADIANCE_DEBUG_ROUTING hooks only after native route record parity and RCS12 env guard tests. No second collector, no diagnostic-to-production pass assumed.

RV4904 incorporated into design and validation.

Reuse native xstats and credited histogram observation boundary; see RV4904 for exact design and parity/deletion gates.

RV4917: RHP09 absorbs RHP16 and is sole observation consumer/policy owner. Native Ctx/Engine credited histogram remains the producer. worker_credited_heat_source.h explicitly describes an inactive reader, not an active collector; do not enable it based on existence. Compare rank/phase/sequence/report multiplicity and model-global protected/remote IDs against current worker source and rad0043/44/45 evidence before replacing. Keep ordered route capture separate from aggregate heat. RHP09 shadow work depends on coverage parity, not new transport.

RV4922: add Qwen35MoE IQ8R/FP8, qwen4exp Flash-Next and deepseek41 observation parity on admitted cells under RUM17. All share MoeQ but router activation, protected/shared IDs, rank mirroring and draft/main domains vary. Compare pre-mask ids/weights against credited counts per layer/phase, model-global expert identities and coverage; never assume Flash-Next geometry. No new collector or re-enable inactive reader. DeepSeek blocked cells do not block existing Flash-Next coverage.

RUM19: one native route/weight identity and observation source across local and helper execution; transport consumption remains separately accountable exactly once. Do not add a parallel helper routing or kernel observation registry. Preserve pre-mask route accounting and native credited reports.

Helper-first: only minimum native route identity, pre-mask accounting and exactly-once checks needed for RUM19 static handoff now. Expanded observation consolidation, diagnostic replay and policy coverage follow as separate RUM16-B work; no full RHP01 closure prerequisite.

2026-12-15 parked: the coverage question was answered on cards (docs: no loss through ring wrap, #869) and the route observer (rad0106, RHP24) now counts every layer; what is left is diagnostic consolidation with no measurable gain. Reopen only if wrong output is traced to heat or route accounting.

## Staged plan (GPT analysis 2026-11-13)

The diagnostics already exist: managed `rad0010_routing_evidence` (`patch.py`, `bc_moe_remote_evidence.h`) reports issued/produced/completed/credited/overwritten/pending, weighted pass counts, source step and phase, oldest-uncredited age in steps, delay p50/p95, ring high-water and stale/duplicate/order/overflow anomalies. Do not add a second counter, a stream wait, an unbounded queue or a new package. Keep the 32-bank ring and HeatEngine unchanged unless measured loss says otherwise.

Measured 2026-11-11 (rank 0): 2K and 4K chunks and a 2K-chunk 131K prefill: zero overwrites. 8K chunk: engine OOM at measuring start (not measured). 64 output tokens do not prove a 64-row verification batch.

Stage 1 (card-free, no lease): v1.17 pin golden/apply/idempotence tests (`test_radiance_rad0010*.py`); independent oracle over (rank, layer, step, phase, reports, bank_generation) for prefill/decode/MTP/mixed; adversarial run-ahead beyond bank depth, delayed/out-of-order/recycled events, gap layer in the contiguous DMA, duplicate credit, overflow, restart/teardown; `heat_mock.mjs`; mutation checks. Conservation: issued = credited + overwritten + pending, and passes likewise; raw per-call `produced` is not unique-bank `issued` under MTP.

Stage 2 (hardware, one short lease per arm, build outside the lease from the exact returned build dir): the missing cells only: actual ~7K prefill, 8K only with a valid memory admission (native plan, not a hand-picked budget; a different layout is a different cohort), a scheduler trace showing real 64-row verification, rank 1+ on `flashnext-tp2xtx-r9700` with no mirrored double count, a deliberate host-ahead/late-DMA stress; matrix driver `rhp01-coverage.sh`, workloads via `bigcherry workload run`.

Stage 3 (conditional, only after measured loss): late but ready -> drain more at the existing seam with real weights; overwritten -> earlier drain then a bounded retired-bank queue sized from layers, experts and the host budget; unavoidable loss -> backpressure at a legal step boundary only with strong evidence and a decode/prefill A/B. If coverage < 99%, RHP04 gates automatic proposals on measured completeness.

Go/stop: completed/issued and credited/issued >= 0.99 after a finite drain on the accepted 7K and 32K arms (or a measured bounded-loss exception with RHP04 disabled); no per-layer GPU sync; unchanged output/KLD; on/off within A/B/A/B noise. Stop on 8K OOM, unverified verification batch, missing rank identity, anomalies, false upstream credit or measured slowdown. This item gates RHP02 slice C (shadow parity); RHP02 slices A and B do not wait for it.

## Implementation-grade notes (2026-10-15)

### Actual pinned call path, ownership and ordering

| Stage | Existing function | Required invariant |
|---|---|---|
| Router produces counts | `Ctx::route_report_impl(layer, RadRouting*)` | Count array indexes are model-global expert IDs, not compact runtime slots |
| Device staging | `route_dev_` | Row complete before asynchronous copy/flush event |
| Host staging | `Ctx::route_flush()` | Copy contiguous reported layers once per pass; event records end-of-copy |
| Discovery | `Ctx::next_histogram(layer, after_step, before_step, landed)` | Only completed banks strictly older than issuing step |
| Consumption | `Engine::tiering_dispatch` -> `HeatEngine::observe` | Original temporal order, exactly one credit, `last_histogram_reports` weight |
| Reuse | `Ctx::mark_credited` and bank reclamation | Old-generation event must not masquerade as new slot |

Do not assume a single layer row is a single router pass: MTP can report repeatedly during one step, and the engine's actual `reports[bank]` captures multiplicity. Do not mistake TP mirrored routes for separate traffic. Use rank-local accounting during collection, then define aggregation with an explicit rank selector or shard-weight contract.

### Concrete telemetry contract

Emit monotonic aggregates, not a log entry per request: `issued_histograms`, `completed_histograms`, `credited_histograms`, `overwritten_histograms`, `stale_event_rejected`, `pending_banks`, `credit_delay_steps_p50/p95`, `buffer_occupancy_high_water`, `prefill_coverage`, `decode_coverage`. A report is **covered** only if its full device histogram landed, the bank was not overwritten, and its multiplicity was applied; distinguish `issued`, `completed` and `credited`.

Reconcile `issued = credited + dropped + pending` after all known GPU events settle (when source semantics support count-per-step). `completed` is a status subset, not an extra addend. Final-drain budget and shutdown timeout must be explicit. If a report is lost, record step/layer/rank/phase and count, but do not silently fill a missing observation with zeros.

### Fix selection decision tree

1. Instrument and reproduce; compare outstanding host issue depth against device completion delay and bank count.
2. If banks are merely late, consume them in order when ready; prove eventual coverage after a finite run.
3. If banks overwrite before drain, evaluate draining completed banks more often, then increasing bank depth; use bounded ring + overflow accounting.
4. Only if data loss remains performance-significant, consider deferred recycling or bounded producer backpressure at a **safe boundary**, with separate latency A/B. Never put a blocking per-layer copy or `hipDeviceSynchronize` in the routing path.
5. The shared RHP02 consumer must reject heat windows below coverage minimum, not pretend interpolation is ground truth.

### Offline fixtures / probes

Use `tools/lab/radiance/heat-placement/heat_mock.mjs::Collector`: delayed completion; out-of-order completion; ring wrap before completion; already-completed bank overwritten; same-step duplicates; steps marked complete only after the source step is finished; shutdown accounting. Extend with variable 1/8/64/1024/4096 rows and dynamic bank size; record observed counts independent from calculated heat.

### Hardware scripts, measurement and exit gate

Capture pinned SHA, patchset, model digest, run ID and exact `--max-num-batched-tokens`. A/B disabled/instrumented, then long prefill 2,048/4,096 chunks, 32K prompt, mixed and MTP 64-row verification. Report per-phase `issued/credited/dropped/pending` and coverage **after settling**, not during run-ahead; compare old temporary diagnostic GPU histogram using same rank/step window. Exit only after no correctness regression and measured scheduling overhead within noise. If coverage still falls below 99%, RHP02 may land a hook but RHP04 automatic proposals must remain disabled.

## Revised 2026-10-31 (GPT review of the plan against radiance 1.14.0 and RAD23; source claims checked)

Validate Radiance 1.14.0 (4a61d72) histogram lifecycle under long prefill, decode and MTP; distinguish completed, credited, pending and overwritten observations (uncredited is not lost). Reuse the existing path: Ctx::route_report_impl / route_flush / next_histogram -> Engine::tiering_dispatch (core/engine.cpp:265) -> HeatEngine::observe (:287, passes the report multiplicity as weight).

Steps:
1. Trace the bank lifecycle and the credited/pending/overwritten counters in 1.14.0; record coverage separately for layers, ranks, phases and draft passes.
2. Reproduce 2K-32K prefill, MTP verification, bank wrap, host run-ahead and shutdown.
3. Implement bounded deferred retirement only where measured loss requires it; no additional GPU histogram producer.
4. Classify missing observations explicitly; never substitute zero demand (layer 48, the MTP layer, is all zero in the 2026-10-17 profile and every draft pass uses it).

Validation: Exact-count synthetic oracle, bank-generation reuse, delayed events, duplicate rejection, overflow accounting, finite shutdown drain; at least 99% completed-report coverage or the loss documented; no mandatory GPU synchronisation or material throughput change.

## Card-free implementation follow-up (2026-11-11)

The managed package `rad0010_routing_evidence` already carries the counters required by step 2 (issued/produced/completed/credited/overwritten/in-flight/pending, pass weights, age, phase and source step). Do not create another GPU-side counter. This slice corrects a diagnostic-only semantic hazard: `core/runtime/ctx.cpp`'s original `if (!ok) continue;` and `route_[...].credited[bank] = true;` are now preserved verbatim, with observer calls alongside them. A tracking anomaly must be **reported, not used to suppress Radiance's histogram selection or HeatEngine credit**. Patch package output is pinned and idempotent against the included v1.16.0 fixture; its C++ oracle models 2,048/4,096/8,192-token chunks across 32K prefill, same-step MTP multiplicity, 64-output-token decode/verify phase classification, delayed events, ring wrap and pending shutdown. This is not v1.17.0 build or GPU evidence.

The 2026-11-04 2K production measurement above remains the only completed GPU evidence. In particular neither the 4K/8K chunk cases nor a **confirmed 64-row** verification batch has been measured, and the synthetic four-bank wrap is not a GPU saturation test. No queue, backpressure, new GPU collector or per-layer wait has been added.

### Lease-holder hardware command (not executed in this slice)

Run from the BigCherry repository root on the GPU lease host. Build first, **outside the GPU lease**, using the current recipe/pin and ensure the source composition builds. Set `RHP01_BUILD` to the *exact build directory reported by that command*; never select an unrelated newest build. Obtain the exclusive GPU lease before the following starts and keep it through every stop. The explicit experiment files put both arms in the same lab service profile and differ only in `routing_evidence`.

```sh
# On the lease host, with tools/env/bigcherry-env.sh sourced:
PYTHONPATH=tools python3 -m bigcherry build --lane radiance-routing-evidence:stock:linux-radiance
# Record the exact resulting build directory from the successful build.
agent-lease acquire gpu -- bash tools/lab/radiance/heat-placement/rhp01-coverage.sh \
  ${BC_WORK_ROOT}/builds/REPLACE_WITH_EXACT_RECORDED_BUILD \
  ${BC_WORK_ROOT}/runs/rhp01-coverage-lease
```

The lease-wrapped `rhp01-coverage.sh` runs each 32K prefill at 2K, 4K and 8K chunks both with diagnostics off and on, followed by 64-output-token MTP/mixed multi-stream and a 131K-token, 2K-chunk ring-wrap candidate; it stops every launch, including after a failing benchmark. It leaves the log/manifest provenance collection to the lease holder, since `stream-bench` output alone does not include the rank-local `RHP01` teardown counters.


**Collection/gates:** retain model/pin/source digest, exact build path, manifest and run IDs, `--chunk`, helper logs, every `RHP01 rank=...` teardown line (each rank and each phase), throughput and output parity on matched off/on arms. The 131K-token prompt with 2K chunks issues at least 64 prefill steps if the request is actually served at that length, crossing the 32-bank index wrap; it does **not** guarantee GPU lag or overwrite. Record the server's actual accepted prompt length and step count. A 64-*output-token* test likewise does not prove a 64-*row* speculative verification batch: obtain a real 64-row verification trace if the scheduler admits one; otherwise mark that cell **not tested**. Compare `issued = credited + overwritten + pending` per phase/rank, `completed` as a status subset, weighted pass totals, oldest age, `upstream_dropped`, rejects and overflow; compare after finite stop/drain, not mid-flight. Require the RHP01 >=99% completed-report coverage gate (or a documented bounded loss), unchanged results/KLD, and no meaningful A/B throughput regression before promoting or removing RHP02's interim collector. If a real run overwrites banks, return to RHP01 step 4 with measured run-ahead depth; do not blindly enlarge the ring or introduce waits.

## Ledger-events

- chg_20261104_085322_a-diagnostic-build-option-now_9638
- chg_20261104_100802_measured-that-the-expert-usage_9903

- chg_20261104_141856_fixed-the-documentation-index_8382

## Change Log

- 2026-11-04T08:53:26.797834+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T10:07:56.063649+00:00 (updated-by): Updated: section:notes
- 2026-11-04T10:08:06.091603+00:00 (updated-by): Updated: section:ledger-events
- 2026-11-04T14:19:00.419056+00:00 (updated-by): Updated: section:ledger-events

## Hardware coverage result (2026-11-11, flashnext-4gpu, build 14dc3b12, lane radiance-routing-evidence)

Runs: `runs/rhp01-coverage-lease` (stream-bench JSON), engine logs `flashnext/engine-1111-230604.log`, `-231347.log`, `-232242.log` (RHP01 lines).

| Arm | Prefill histograms produced / credited / overwritten / lost | Decode produced / credited / pending at stop | Draft (MTP) credited / pending |
|---|---|---|---|
| 2K chunk, 32K prompt | 1056 / 1056 / 0 / 0 | 3360 / 3312 / 48 | 75 / 1 |
| 4K chunk, 32K prompt | 672 / 672 / 0 / 0 | 3312 / 3264 / 48 | |
| MTP 1/4/8 streams + 131K prompt (ring wrap, 32 banks) | 3840 / 3840 / 0 / 0 | 10656 / 10608 / 48 | 269 / 1 |

No routing evidence is lost or overwritten; `upstream_dropped=0`, delay p95 2 steps. The 48 pending decode histograms are the final step's 48 layers, still in flight at shutdown, not loss. The earlier "~2% credited" reading counted banks still in flight. Diagnostics cost nothing measurable (decode engine tok/s off/on: 124.0/124.7 at 2K, 119.6/120.2 at 4K). The 8K-chunk arm cannot start on flashnext-4gpu (engine out of memory at the measuring start), so it is not measured. Conclusion: no lossless-staging change (Step 4) is needed.
- 2026-11-13T03:54:33.664505+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4789
- 2026-11-30T00:44:50.714136+00:00 (updated-by): Updated: section:title, section:acceptance_criteria
- 2026-11-30T00:44:58.543751+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:45:39.704944+00:00 (updated-by): Updated: section:acceptance_criteria
- RV4820
- 2026-11-30T01:58:22.365342+00:00 (updated-by): Updated: section:acceptance_criteria
- 2026-11-30T02:00:23.255047+00:00 (updated-by): Updated: section:notes
- 2026-11-30T03:50:35.467978+00:00 (updated-by): Updated: section:notes
- RV4904
- 2026-12-02T00:39:03.508643+00:00 (updated-by): Updated: section:notes
- 2026-12-02T00:41:52.506993+00:00 (updated-by): Updated: section:notes
- 2026-12-02T00:42:08.559758+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-02T00:42:14.211431+00:00 (updated-by): Updated: section:detailed_solution, section:validation
- 2026-12-02T00:46:03.956534+00:00 (updated-by): Updated: section:detailed_solution, section:validation, section:notes
- RV4917
- 2026-12-02T01:04:14.919131+00:00 (updated-by): Updated: section:notes
- 2026-12-02T01:11:00.416465+00:00 (updated-by): Updated: section:acceptance_criteria
- RV4922
- 2026-12-02T02:10:06.878485+00:00 (updated-by): Updated: section:notes
- 2026-12-02T02:46:47.980442+00:00 (updated-by): Updated: section:standards
- 2026-12-02T05:11:05.242238+00:00 (updated-by): Updated: section:notes
- 2026-12-02T06:01:47.698888+00:00 (updated-by): Updated: section:notes
- 2026-12-15T12:48:47.183091+00:00 (updated-by): Updated: priority='P3', section:notes
- 2026-12-18T08:41:20.806859+00:00 (state-transition): State: pending → deferred
