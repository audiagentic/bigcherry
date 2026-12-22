---
id: RUM62
order: 0
plan: patching-radiance-upstream
state: superseded
created-at: '2026-12-20T21:02:43.387940+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-2
work: M
priority: P1
---

# Patch surface policy: tuning patches on upstream launch and chaining internals go upstream or retire; our own kernels and gfx11 rewrites stay

## Description

Most 2.11.0 losses came from our patches and rewrites meeting upstream tuning of launch and chaining rules for a different card (RDNA4), not from our own kernels. This item sets which of our changes stay and which are sent upstream or dropped, so each bump carries less that can clash. Keep: features with no upstream equivalent (remote MoE, KV tiering, pipelined prefill, helpers), our own kernels for new types (the duplicate audit counted 63 of 108 registered rows), and the gfx11 int8 rewrite rules. Move or retire: performance-tuning patches that edit upstream launch, chaining, wave-count or threshold rules (rad0112 to rad0116 and the like).

## Steps

1. List every patch and rewrite block that edits an upstream launch, chaining, waves-per-EU, load-hint or routing-threshold rule; mark each as feature, our-own-kernel, or upstream-tuning. 2. For each upstream-tuning item, write the upstream issue or pull request text with the stamp and code-object evidence and give it to the owner; upstream already accepted issue 1481 and PR 1486 (chain occupancy) for the next release, so drop the superseded parts at that release. Do not open anything at upstream without the owner's approval. 3. Where the GPU-specific part cannot go upstream (gfx1100 or gfx1201 only), keep it as a rewrite rule in libr3d-bc or libr4d-bc, not a patch on upstream source. 4. Delete the 24 duplicate kernel rows and decide the 8 unsure ones after re-measuring at 2.11.0 (RUM55). 5. After each release, drop a patch when upstream ships its fix, and record which patches were dropped.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

patch-lint and the unit-ownership test pass; after a release each retired patch is gone and the profile comparison of RUM60 shows no regression against the previous release.

## Effort & Risk

Medium. Upstream reports need the owner's approval; a rewrite rule is still tied to upstream source text and can still drift.

## Standards



## Acceptance Criteria

Every upstream-tuning patch has an owner, an upstream report (or an owner decision not to report) and a retire condition; the count of patches that edit upstream launch or chaining rules falls at each bump.

## Notes

Related: RUM52 (fewer, larger anchors), RUM55 (kernels out of patches), RUM60 (upstream watch), RUM61 (current losses).

2026-12-22 (AEDT): superseded, merged into RUM60.

## Change Log

- 2026-12-20T21:02:43.387940+00:00 (created-by): Created by bigcherry-2
- 2026-12-20T21:03:38.851355+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:effort_risk, section:acceptance_criteria, section:notes
- 2026-12-21T23:31:39.685035+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:31:45.445161+00:00 (state-transition): State: pending → superseded
