---
id: RAD19
order: 0
plan: patching-radiance-rdna3
state: superseded
created-at: '2026-10-23T00:48:25.505935+00:00'
breadth: ''
skill: intermediate
created-by: agent
work: S
---

# moe-remote helper: derive expert slice split and dtype from the model, not Flash-Next constants

## Description

The moe-remote helper's tensor-parallel slice mode (R3_MOE_WORKER_ENGINE_RANKS=2, each helper computes its engine rank's slice of every expert) is hand-rolled in engines/radiance/components/moe-remote/moe_lane_common.h: kExpertWidth = 640, kRankWidth = 384 (rank 0 takes 384 columns, rank 1 the other 256, alternating by gate/up parity via rank_slice_lo/rank_slice_width), and kDtype = "w4nl64a8h". It mirrors radiance's own TP=2 split for Qwen3.8-Flash-Next but is our copy, not derived from the engine or the container, and moe_remote_gpu.h:92 refuses any expert width other than 640 in that mode. This violates the owner rule 'nothing model-specific in code; derive over configure' (CLAUDE.local.md, RCS09/RCS10). The current best layout uses ENGINE_RANKS=1 (full-width experts), so this only bites if the sliced mode is revived or another model is served.

## Steps

1. Find where radiance itself decides the per-rank expert split for --tp 2 (placement / weight sharding code in the pinned source) and whether it is exported (container metadata, plugin ABI, or the engine's published layout).
2. Make the helper take the split and expert dtype from that source (or from the container's shape: intermediate width, rank count) instead of kExpertWidth/kRankWidth/kDtype.
3. Remove the width-640 refusal in moe_remote_gpu.h once the split is derived; keep a refusal only for shapes the kernels genuinely cannot serve, with the reason stated.
4. Re-verify bit-identity of the sliced mode against the current constants on Flash-Next (replay harness, --compare), and with a second MoE model if one is available.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

engines/radiance/components/moe-remote/moe_lane_common.h (kExpertWidth, kRankWidth, kDtype, rank_slice_lo/width)
engines/radiance/components/moe-remote/moe_remote_gpu.h (width-640 refusal, ~line 92)
engines/radiance/components/moe-remote/r3_moe_worker.cpp (slice selection)
engines/radiance/components/moe-remote/tests (r3_moe_shm_test, r3_moe_backend_test)

## Validation

r3_moe_worker --compare / --replay-sweep on Flash-Next captures: sliced-mode output bit-identical before and after; component tests (r3_moe_shm_test, r3_moe_backend_test) pass; no remaining 640/384/w4nl64a8h literals in the helper's selection path.

## Effort & Risk



## Standards



## Acceptance Criteria

No Flash-Next constants (640/384/w4nl64a8h) left in the helper's selection path; split and dtype come from the container or the engine; sliced mode bit-identical to today on Flash-Next; a shape the kernels cannot serve is refused with the reason.

## Notes

Raised 2026-10-23 while discussing why the helper exists instead of using the engine as an expert host (RAD02 rationale: radiance has no expert-parallel mode; TP splits every layer and needs every rank on one kernel library). Not urgent: the working layout runs full-width experts. Related: RAD02 (inverted expert-parallel layout), RAD18 (helper transport work, R3_MOE_WORKER_COMBINE).



BACKLOG TRIAGE 2026-11-04 (revalidated against main 6eb31a708): the proposed disposition "MERGE into RCS09 with explicit TP-slice migration" was NOT applied; this item stays open. Why: engines/radiance/components/moe-remote/moe_lane_common.h:34-45 still defines the 640/384 split and W4 dtype, and moe_remote_gpu.h:101-102 still refuses other sliced widths. docs/planning/active/build-radiance-components/RCS09.md:62-78 covers shape and expert-width generalisation but not the TP parity/slice contract or sliced-mode bitwise replay; RAD23.md:122 explicitly depends on RAD19 metadata. Active items that reference this one: RAD23. Keep the slice contract and Flash-Next bit-identity gate explicit until RCS09 incorporates TP-specific extraction, dtype and replay acceptance.

2026-11-30 RV4863: RCS12 owns exact live slice audit, metadata-derived geometry and dtype or refusal, guard, component and bitwise replay gates.

## Execution gate review (2026-10-23)

- Pull exact per-expert width, quantization/dtype, rank count, and gate/up pairing from authenticated container metadata or radiance's actual exported layout. Reject absent/inconsistent metadata and unsupported alignment; never infer dtype from a model filename.
- Implement the **metadata extraction/shape validation** as a standalone, hardware-free slice/PR before RAD23-A; consume the same typed shape contract in RAD23-A's H/R layout (avoid two competing shape authorities).
- Keep full-width H=2/R=1 working unchanged. Only enable sliced R>1 after byte-identical Flash-Next replay, negative-shape tests and a second-model probe where available. Do not broaden kernel shape support without its own performance/quality evidence.

## Change Log

- 2026-10-23T00:48:25.505935+00:00 (created-by): Created by agent
- 2026-11-04T04:23:58.666985+00:00 (updated-by): Updated: section:notes

## Reviews

- RV4863
- 2026-11-30T04:15:32.399452+00:00 (updated-by): Updated: section:notes
- 2026-11-30T04:21:56.140837+00:00 (state-transition): State: pending → superseded
