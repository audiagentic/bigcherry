---
id: RSC30
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-11-30T16:54:36.487499+00:00'
breadth: ''
skill: ''
created-by: agent
priority: P1
work: L
---

# Host KV tier as a swappable cache method: bounded-writeback with prefix closure

## Description

Owner direction 2026-12-01: the host KV tier policy becomes a swappable cache method. Early copies stay, but a host copy of an entry still in VRAM must be reclaimable, so host memory mainly adds capacity. Replaces the RSC26 step 4 question of turning today's copy-everything tier on by default: that waits for this item. Agreed design: docs/design/radiance-kv-cache-methods.md.

## Steps

1. Seam with behaviour unchanged (owned kv-cache component, small managed patch, differential trace test, native key kv_cache_method). 2. bounded-writeback with mechanism-owned prefix closure and the contract and trace tests; GPU qualification; remove copy-all. 3. Decide tier default-on from the qualification (with RSC26 step 4's sizing). Later, separately: pin the arena after ready; DMA copy-list transport after an A/B.

## Detailed Solution & Technical Design

One mechanism enforces prefix closure and transfer safety; a method only proposes copies and reclaim. First methods: copy-all (temporary, the present behaviour, for the seam proof and the A/B) and bounded-writeback. See the design document.

## Code Samples & Guidance



## Files



## Validation

Per slice, the card-free tests listed in the design document. For slice 2, short leased GPU runs on the production 27B three-way layout: decode and prefill step times with copies running against tier off, flush stalls under pressure, distinct retained tokens against copy-all, return time to a long prefix, content verification with kv-tier-verify.

## Effort & Risk



## Standards



## Acceptance Criteria

bounded-writeback retains more distinct reachable tokens than copy-all on the same trace and host size, keeps copying early with a full host, leaves no unreachable entry, passes content verification, and shows no decode or prefill regression beyond the baseline's spread; copy-all is then removed.

## Notes

RV4911: follow-up only after existing bounded-writeback gates. Investigate common deferrable transfer admission with RHP13 via native Mover/stager and IdleTiers copy pacing, not a new scheduler or merged KV/weight state machines. Demand progress and required reclaim are mandatory. Measure PCIe contention, no lock-held waiting, reject before mutation or safely abandon. Separate replay/hardware gate; existing acceptance unchanged.

## Change Log

- 2026-11-30T16:54:36.487499+00:00 (created-by): Created by agent
- 2026-11-30T16:54:50.895878+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria

## Reviews

- RV4911
- 2026-12-02T00:42:25.754238+00:00 (updated-by): Updated: section:notes
