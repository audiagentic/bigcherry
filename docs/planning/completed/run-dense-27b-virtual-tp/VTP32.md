---
id: VTP32
order: 32
plan: run-dense-27b-virtual-tp
state: superseded
created-at: '2026-11-12T07:38:53.993312+00:00'
breadth: ''
skill: advanced
created-by: agent
work: M
priority: P1
---

# Per-op-kind split tuning: measure each card's cost per layer kind and solve the tp_ownership split

## Description

The cards do not run every layer kind at the same rate. gfx1100 emulates fp8, so an XTX is much slower than the R9700 on MXFP4/fp8 GEMMs but runs int8 natively. Decode GEMMs at small M are memory-bound (XTX 960 GB/s against R9700 ~640 GB/s), while prefill GEMMs are compute-bound (the R9700 leads on fp8). Attention, the delta-net scan and the feed-forward each have their own cost per card.

Tensor parallelism splits within a layer, never by layer: every rank holds all 64 layers. `--tp-ownership` (rad0018/rad0019; manifest `tuning.tp_ownership`) already sets the share of each layer KIND independently:
- `kv` (and `q` = kv x 6): the 16 attention layers;
- `lk`/`lv` (v = 3k on each rank): the 48 delta-net layers;
- `ffn`: every layer's feed-forward rows.

Instances of one kind have identical shapes, so per-instance shares would not help. The kind is the right granularity, and finer granularity inside a layer is fixed by the column-then-row parallel pairs (gate/up with down, heads with o_proj).

This item turns the hand sweeps into a solver. Measure each card's cost per op kind and per regime, then choose the shares that minimise the sum over layers of the slowest rank's time (compute plus its all-reduce wait). Each all-reduce waits for the slowest rank of that layer, so per-rank totals can balance while per-layer waits still add up.

## Steps

1. A calibration run per card, op kind and regime: `--profile-ops` per-op ms and calls (and the wait column) at decode (1/4/8 streams) and prefill (2048/8192 tokens), MXFP4 and w8a8.
2. A cost model per rank: t_kind(rank, share, M) from the calibration, plus the all-reduce cost per call (VTP31).
3. A solver (tools/bigcherry, card-free): integer shares under the constraints (whole KV heads, q = 6 kv, lv = 3 lk, FFN in the weight format's block multiples, sums equal to the model's totals). It minimises the workload-weighted sum over layers of the per-layer maximum, and emits the `tuning.tp_ownership` spec and a layout settings line.
4. Validate the solver's split against the best hand split by ABBA, per format.
5. Per-workload profiles: a latency (decode-weighted) and a throughput (prefill-weighted) split as separate layouts; a run picks one in its manifest.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

- Card-free unit tests of the solver's constraints (refuses an infeasible model, sums and ratios hold).
- ABBA solver split against the hand split, per format, at 4/6/8 streams with speculation on.

## Effort & Risk



## Standards



## Acceptance Criteria

- The solver emits a valid spec for any model and card set from calibration data alone (no model or card named in code).
- On supported current IQ8R and IQR formats its split is within noise of, or better than, the best hand split at 4/6/8 streams.
- Splits are chosen per layout or run, never compiled in.

## Notes

Hand-sweep data: VTP14.md (N2 rebalance, split sweep, N6). Profile tooling: ${BC_TASK_TMP}/vtp14/prof_split.py, prof-where.sh. Spec form and checks: rad0018 README.

**2026-11-14.** At 5,5,6 the R9700 still waits 69 us of a 370 us decode cycle (VTP36). Scaling compute by share balances near 4.5 / 4.5 / 7 sixteenths (+9% at 8 streams, derived) at ~-9% cache tokens, because the R9700's KV pool binds with the XTX's: the solver's objective needs a cache-capacity term or constraint. In prefill at depth the XTX ranks are critical through attention (KV heads, not movable) and the delta-net scan (~10x the R9700 per head); calibrate prefill at 50k-100k as well as 2048 / 8192. Solve after VTP37 step 3a (it moves the XTX's decode cost per share).

2026-11-22 final BCOP authority reconciliation (BCOP32): The dense-model-specific hetero split recommendation is already owned by VTP32 and native tuning.tp_ownership, constrained by exact per-kind measured compute/collective wait, KV capacity and physical topology; do not adopt the superseded RPL01 generic scheduler or cross-engine autotuning module. Matched A/B evidence remains required before changing the physical split. Original source and reviewed decisions: docs/evidence/2026-11-22-bcop-final-disposition/README.md

2026-11-26 next execution roadmap (docs/planning/NEXT_EXECUTION_ROADMAP.md; main 725bd8951). Assumes native YAML serving cutover and initial min-cap qualification accepted; does not claim they are done. Stage 4 after current collective/launch changes: solve per-kind ownership against exposed measured rank costs, actual short/long prefill and decode, KV capacity and group divisibility. Use native tuning.tp_ownership; no new scheduler. Rank order must match completed RSC05. Do not pick one ratio by nominal bandwidth.

2026-11-30 owner-approved controlling format scope: Use measured native IQ8R/IQR per-card and per-kind split costs, current actual M/K/N, KV capacity, group divisibility and native tuning.tp_ownership. Retire mandatory MXFP4 trunk calibration and comparison; its timings are historical. XDP10 is deprecated; no heterogeneous variant loader. Preserve hand-split parity and current 4/6/8-stream gates.

2026-11-30 RV4866: VTP36 owns per-kind measured TP3 solver, KV capacity constraints, best hand split comparison and current native format gates.

## Results so far

- MXFP4, `--profile-ops`, one stream depth 7: XTX compute 3468 ms against R9700 2263 ms at 6/6/12. Bandwidth weighting (more on the XTX) made the XTX +10% slower.
- MXFP4 sweep (4/8 streams, spec off and depth 3): 6/6/12 had the shortest step in 3 of 4 regimes.
- w8a8 sweep: delta-net 6,6,4 and FFN 6656,6656,4096 is +13% at 8 streams (spec off) and +7% (spec on). Int8 favours more work on the XTX.
- KV head placement (w8a8): 1,1,2 beats 2,1,1 on capacity (12.15 against 11.72 GiB) and speed.
- The optimum differs by regime (decode against prefill) and by weight format. A single static split must compromise: the split is fixed at load because the weights are resident per rank.

## Change Log

- 2026-11-12T07:38:53.993312+00:00 (created-by): Created by agent
- 2026-11-12T07:40:13.909697+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria, section:notes
- 2026-11-14T06:59:34.819823+00:00 (updated-by): Updated: section:notes
- 2026-11-22T06:46:16.990165+00:00 (updated-by): Updated: section:notes
- 2026-11-25T18:52:17.718295+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4777
- 2026-11-30T00:19:05.647259+00:00 (updated-by): Updated: section:notes
- 2026-11-30T00:30:24.388678+00:00 (updated-by): Updated: section:acceptance_criteria
- RV4866
- 2026-11-30T04:16:00.464498+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:22:21.938419+00:00 (state-transition): State: pending → superseded
