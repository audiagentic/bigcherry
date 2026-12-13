---
id: RUM34
order: 0
plan: patching-radiance-upstream
state: completed
created-at: '2026-12-06T10:41:47.546838+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: L
priority: P1
---

# Cost-based plan-time row selection: measured per-band costs choose between valid rows (R13)

## Description

Radiance picks a kernel row once per op, M band and domain at plan time, by absolute library order, then declared priority; M bounds in row declarations are hand-set constants. Let measured per-row costs decide between rows that are both valid at a band, with priority as the fallback when no cost is recorded. Scope and trace: the R13 scoping report (selector walk, tune cache keying, the five slices). The hierarchy invariant (a lower-ranked plugin never outbids a higher one) stays for the in-plugin slice; the cross-library cost pool is an opt-in upstream proposal. Motivation: libr3d-bc's M >= 65 bound was a typed constant, and the measured result showed no end-to-end gain from it on the 27B; derived selection would let upstream rows win where they win and ours where we do.

## Steps

- - [ ] Writer: record a tune request for every ok candidate per band, not only the resolved row; rad-tune writes one cache row per candidate at its best axis point (no format change)
- - [ ] Selector hook: a measured cost overrides priority between rows both valid at a band (both sides costed); priority is the fallback; identical behaviour with no cache; trace records cost and source
- - [ ] Bands and observability: confirm the band fixed point under cost-moved winners; print the cost source per band in the debug graph; cross-check a plan against rad-kbench timings
- - [ ] RAD47 retirement: populate the cache on the gfx1100 pair, drop the five selection rules for the mxfp4a8 family, keep the codegen rewrites, qualify bytes and timing before and after
- - [ ] Per-op library order (found in the 27B libr3d A/B, 2026-12-06): `--kernels` is one hierarchy for every op, and the registry's per-op index is already sorted by plugin order, so an op-scoped override is a small selector input. Proposal in our words: an optional second list, `--kernel-ops OP[,OP...]=LIB[,LIB...]`, read with the same splitter as `--kernels`, that replaces the hierarchy for just those ops (libraries it names must be in `--kernels`; a library missing from it is a startup error). `index_rows_` sorts each op by the op's own order when one is given and by plugin order otherwise, so with no override the behaviour is unchanged. Collectives are never listed, so they stay with the per-architecture library (the all-reduce rendezvous is shared only by libr3 and libr4d; libr3d-first in `--kernels` makes libr3d's `ar_gather_3rank_host` match on the gfx11 ranks while rank 2 runs libr4d's, and startup stops). Needs: manifest field and engine option, one registry test per case (override, unset, unknown library), a debug-selection line naming the override. Upstream first; do not patch.
- - [ ] Upstream proposal: cross-library cost pool as an opt-in hierarchy group, with spec text, so override libraries stop needing head-of-hierarchy listing to win rows
- - [x] Qwen4 three-rank world without the helper (2026-12-07, release 2050.7.0): a gfx1100 x2 + gfx1201 world needs `x-bigcherry.ranks` (the engine then gets `--rank-devices`; the one-architecture filter note is only a note). The target declares at three ranks (attention on two, the third takes the delta net's remainder), but the DFlash2 drafter refuses: `draft num_attention_heads = 16 is not divisible by world_size = 3`, because `qwen4exp_fp8` never sets `tp_owned_ok` (qwen35 does, so its drafter follows `--tp-ownership`) and `drafter_geom` in `rad_arch.h` divides evenly otherwise. Measured with the drafter off: 1 stream 32.4 tok/s (39.6 engine, 25.3 ms a step), the same step as the helper layout without drafter (25.4 ms), but 6 streams 56 against 132 tok/s and prefill 7k/28k 6.98/20.50 s against 1.88/5.71 s; the 19 GiB n-gram table is held in VRAM on every card. A replicated drafter would not close that, so the route is dropped; an upstream proposal (replicate the drafter when `n_head_all % world != 0`) stays open only if a three-rank layout is wanted for another reason. No architecture override mechanism exists (one plugin per architecture id and quantisation), so a local fix would be a managed patch.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Closed as a documented upstream proposal; no local implementation is required.

## Effort & Risk



## Standards



## Acceptance Criteria

- The cost-based plan-time selection design is written and filed as an upstream proposal.
- Reopen only for a measured winner that the existing eligibility and priority rules cannot express.

## Notes

2026-12-11: RUM32 D3 native handoff is now the consumer of this work. Old libr3 is gone; use same-pin libr3d-bc versus pristine libr3d, not historical libr3 as a live comparator. Qwen4 kbench evidence docs/evidence/2026-12-11-qwen4-kbench-rows shows both native wins and owned wins plus missing quantised MoE. Absolute library order remains unsafe across all ops; first use precise row eligibility and remove proved redundant overrides. Only propose the upstream per-op/cost seam if needed to express a measured winner; do not add a private parallel selector or hard-coded M crossovers. D2 does not depend on cross-library cost selection.

Managed patch for the in-plugin slice (rad0016 already patches the same selector code); upstream first for the cross-library slice. Depends on nothing; informs RUM32's deletion of hand-set bounds.

Closed 2026-12-13 on the RUM16 reconciliation: RAD47/MXFP4 removal made the original mandatory migration obsolete.

## Change Log

- 2026-12-06T10:41:47.546838+00:00 (created-by): Created by bigcherry-1
- 2026-12-06T10:42:09.933920+00:00 (updated-by): Updated: section:description, section:steps, section:notes
- 2026-12-13T11:29:26.845498+00:00 (state-transition): State: pending → completed
