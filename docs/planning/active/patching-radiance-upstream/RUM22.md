---
id: RUM22
order: 0
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-02T17:27:50.137740+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P2
---

# DeepSeek IQ2 on the XTX pair: gfx11 native IQ2 expert and scored-router rows, and the IQ2 helper path

## Description

Owner decision 2026-12-03: make DeepSeek IQ2_XXS text runnable with the 7900 XTX pair in the layout (VRAM plus host RAM, helper experts), instead of the R9700-only engine with the 110.6 GB Engram table on disk, which the fit report names as the only layout the current code supports (docs/evidence will carry the fit report; source: DeepSeek fit analysis, 2026-12-02). Missing pieces the fit report and the F4 declaration receipts name: (1) no gfx11 device row for moe_gemm_ggml iq2_xxs and none for the scored router (router_scored_topk); gfx12 rows exist as source candidates only; (2) the helper path knows only W4NL64 and block FP8 (serving/experts.cpp:29-67,99-117; moe-remote/moe_remote_gpu.h:150-166; archs.yaml:15-38), so IQ2 helper execution must arrive through the NATIVE shared expert path of RUM19, never as a new format in the legacy Runner; (3) the Engram table placement and its disk backing (110.6 GB) and any very small SSD tier sizing, which needs measured per-card allocations from a leased start. This item starts only after RUM19 closes the helper migration for W4 and IQ8R, except the gfx11 kernel rows (1), which are native kernel work that can proceed earlier through the libr3 component with RCS27 independent row oracles and the unit harness.

## Steps

S1 gfx11 iq2_xxs moe_gemm_ggml device row and scored-router row in the libr3 component (native rows, no private dispatch table), each proved with the unit harness against the libref/libavx reference at the shapes of the F4 declaration receipt (resource records, output hashes, replay of changed rows) and an RCS27 oracle; no serving A/B. S2 after RUM19: IQ2 helper execution through the shared native graph (declaration receipts for the helper role), with the fit-derived layout (XTX pair as helpers or engine ranks as the receipts allow). S3 layout and fit: derive per-card expert counts, pinned RAM and the smallest SSD or mapped-Engram footprint from a measured leased start (no hand-picked constants), then one leased bring-up under the RUM17/RHP12 gates. Each model cell is admitted separately; a cell that cannot meet its gate stays BLOCKED with the exact missing row named.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

S1: unit-harness records and bit-exact or documented-bound comparisons per row and shape, mutation-sensitive tests, composition passes for the production set; S2/S3: RUM17 receipts per projection, same-checkpoint parity, measured peaks (pinned and pageable RAM, VRAM per card, PCIe, SSD), RHP12/RCS27 gates unchanged.

## Effort & Risk



## Standards



## Acceptance Criteria

DeepSeek IQ2 text runs on the XTX pair layout through the native shared expert path with measured budgets inside the 180 GB host limit and no more than the agreed very small SSD tier, or each unmet cell is recorded BLOCKED with the missing row or code named; no new format in the legacy Runner; kernel rows carry unit-harness and oracle evidence; the production set and the qualified W4 and IQ8R baselines are unchanged.

## Notes



## Change Log

- 2026-12-02T17:27:50.137740+00:00 (created-by): Created by agent
- 2026-12-02T17:28:08.876436+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
