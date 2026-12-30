---
id: RUM87
order: 23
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

1. [x] Read how the fleet counts free memory after a park, and confirm or reject the likely cause. Rejected, 30 December; see below.
2. [ ] Parked, 30 December. Starts when a layout runs two models in one engine; none does today, and the only cost is one full load instead of a resume. Then: let a resume wait until the free figure stops rising, as an unload does, and test the switch in Validation. Nothing is reported upstream for now.

## Detailed Solution & Technical Design

Read in the 2.14.0 source and in the logs of the RUM86 check, 30 December. No cards.

- **The likely cause above is wrong.** A parked model's memory stays with the engine on purpose, to be mapped again quickly. The fleet counts it as free (`a_props` in `core/device/aql.cpp` adds these spares). So the driver's 18.6 GiB in use after a park is no fault, and the engine still offered Qwen4 17.6 GiB on that card.
- **What fits the logs.** The free figure is the lower one of two driver counters, plus the spares. The source says itself that the counter trails after a free. Qwen4's failed start gave the spares back to the driver, and right afterwards the resume read 5.8 GiB. The engine then unloaded the 27B, which returned only 0.5 GiB of spares on that card, and the 27B loaded there in full. So the memory was free, or became free within moments. Card 2 shows the same: 23 GiB returned, and just after it only 11.2 GiB reported.
- **So:** the resume trusts one early reading and gives up, where a short wait would do. Not proven by a run; the log has no times.
- **Not explained:** why 17.6 GiB and not about 22 GiB could be offered to Qwen4. That refusal is what starts the sequence.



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
