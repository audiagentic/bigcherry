---
id: RUM87
order: 12
plan: patching-radiance-upstream
state: pending
created-at: '2026-12-29T16:20:04.470206+00:00'
breadth: ''
skill: intermediate
created-by: bigcherry-4
work: S
priority: P3
---

# A parked model cannot resume after another model is refused in one engine

## Description

Found during the [RUM86](../../completed/patching-radiance-upstream/RUM86.md) card check ([evidence](../../../evidence/2026-12-30-rum86-exchange-park/README.md)). In one engine with the three-card 27B and Qwen4-35B in an exclusive group, Qwen4 is refused for lack of room after the 27B has been loaded, and the parked 27B then cannot resume: it needs 17831 MiB on card 0 and at most 5838 MiB can be made free. The engine unloads it and loads it fresh. Release 2140.0.0 and the build with rad0150 give the same figures.

Likely cause, not proven: the fleet counts free memory from the driver (`fleet.cpp`, `free_on`), and parked memory seems to stay mapped by the engine. After a park that reports 57.5 GiB off its cards, the driver still counts 18.6 GiB in use on each XTX.

Effect: one engine cannot switch between two large models on this host. Production layouts hold one model each, so nothing in use is affected.

## Steps

1. [ ] Read how the fleet counts free memory after a park, and confirm or reject the likely cause.
2. [ ] Decide whether to fix it, report it upstream or leave it, since no production layout uses two models in one engine.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

A switch from the 27B to a second large model and back, in one engine, with the second model answering.

## Effort & Risk



## Standards



## Acceptance Criteria

- The cause is known
- The 27B resumes after the other model has run, or the owner has decided to leave it

## Notes



## Change Log

- 2026-12-29T16:20:04.470206+00:00 (created-by): Created by bigcherry-4
- 2026-12-29T16:20:12.866624+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-29T16:33:28.213627+00:00 (updated-by): Updated: order=12
