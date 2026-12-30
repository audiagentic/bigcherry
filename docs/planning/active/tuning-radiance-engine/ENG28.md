---
id: ENG28
order: 35
plan: tuning-radiance-engine
state: pending
created-at: '2026-12-30T04:08:59.284079+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P3
---

# Tune the small decode kernels: gather, top-k and output products

## Description

Asked for by the owner on 30 December 2026. Plan only.

A user of Radiance reports gains from tuning 20 kernels for small steps: collecting expert results, choosing the best tokens or experts, and output products. Radiance has a tool for this (`rad-tune`). It tries the settings that a kernel offers for the shapes of one model on one card, and stores the best.

**What we know.** In 2.14.0 many of these small kernels offer nothing to tune: the XTX and R9700 forms of the expert collection, the output product in 8 bit and the best-token merge are fixed. Some do offer it, such as the general best-token search and the joint routing kernel on the R9700. So the work is partly tuning and partly choosing between two existing kernels.

## Steps

1. [ ] **List, no cards.** For each production layout: the small kernels of a decode step, their share of its time from stored profiles, and whether 2.14.0 lets us tune them. Drop everything below 1 % of the step.
2. [ ] **Is our tuning applied?** Show from one existing start log whether each layout uses stored tuning results, and for which kernels.
3. [ ] **Isolated runs** for what is left: `rad-tune` where settings exist, `rad-kbench` with all matching kernels where they do not. Row counts from real steps: 1, 4, 8, 16 and 32.
4. [ ] **One served pair** for each layout with a winner, all winners together.
5. [ ] Ship winners as stored tuning or a kernel choice. Write a new kernel only if one part takes over 3 % of a step and a faster form is known.

## Detailed Solution & Technical Design

Start with NemoChonk and Qwen4. They have the shortest steps, so small kernels count most there. Much of a small kernel's time is starting it, which tuning cannot change. Read the gap between launches beside the kernel's own time, or a gain in isolation will not appear when served.

Results belong to a card type, a shape and a release. The stored file must be ignored when one of them changes. No model name in the choice.

[RUM91](../patching-radiance-upstream/RUM91.md) already compares three of our expert kernels; do not repeat those.

## Code Samples & Guidance



## Files

- stored tuning data of the release, or the kernel choice in `engines/radiance/components`
- `tools/lab/radiance/aql_stamp_summary.py` for the time of each kernel

## Validation

Every candidate gives the same bytes as the present kernel, or passes the reference test where the order of sums differs. Isolated times in both orders. The served pair uses the production file unchanged except for the tuning.

## Effort & Risk

Medium, mostly card-free up to step 3. The likely result is one or two per cent. Risk: a setting that wins for four rows loses for sixteen; keep it limited to the sizes where it wins.

## Standards



## Acceptance Criteria

- [ ] The list with time shares and what can be tuned is recorded for all five production layouts.
- [ ] Each candidate is shipped or rejected with its numbers.
- [ ] No decode speed is lower at 1, 4 or 8 clients.

## Notes

## Change Log

- 2026-12-30T04:08:59.284079+00:00 (created-by): Created by bigcherry-3
