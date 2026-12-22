---
id: RSC31
order: 0
plan: run-serving-configuration
state: completed
created-at: '2026-12-02T02:28:52.570913+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P2
---

# RAM cache follow-ons that do not gate production

## Description

Work on the host RAM KV cache that is useful but not needed to qualify it for production (RSC30 carries the gating work). Split out 2026-12-02 so RSC30 can close on its gates. Evidence: docs/evidence/2026-12-02-rsc30-ram-cache-fullsize and docs/evidence/2026-12-02-rsc30-reply-stability.

## Steps

1. Snapshot-slot sizing: the engine holds max-num-seqs x (retention ladder + 1) linear-state snapshot slots (72 in production, about 170 MiB each); that caps how many idle conversations are resumable, with or without the tier, and a tier entry whose snapshots are gone cannot be resumed. Design slot count from the runtime memory plan and layout (no fixed multiple), through the managed config; today a checkpoint-slots value in the file is refused unless it equals the derived one. 2. Cap restores at the deepest surviving snapshot: admission restores before the lookup and restorable_from returns the whole off-device chain ignoring snapshots (copies back KV it then recomputes); give up unresumable tail first; count no-snapshot admissions and unresumable host bytes. 3. Early prefix publication (rad0083, merged, off by default): the off against on card A/B with staggered same-head arrivals (setting takes effect, later requests reuse sooner, decode level, replies equal), then stage 2 (followers wait on an in-flight publication, late adoption by a request already prefilling). 4. Step-time attribution if the +6 ms decode p99 is not explained by RSC30's run. 5. MemFree-aware sizing: the derived host size and its admission check must use memory that is actually free (page cache counted as available made the first full-size start swap). 6. Per-request counter deltas lag one request in /sessions; a synchronous per-request receipt would make restore evidence exact. 7. Pin the arena after ready; DMA copy-list transport after an A/B (carried from RSC30).

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Each step: card-free tests for the code, then a recorded GPU run against the same build without the change with decode and prefill reported separately, replies compared at equal cached counts, and the memory gate on MemFree.

## Effort & Risk



## Standards



## Acceptance Criteria

Each step is either done with its evidence or explicitly dropped; none of this is required for RSC30 production qualification.

## Notes

Merged from RSC28 (2026-12-22 (AEDT)): RAM offload with RDNA2 (gfx1030), helper layouts first, engine-rank support a separate decision. Not required for production. Acceptance carried over: RDNA2's role in RAM offload is stated from tests, and an unsupported layout turns the tier off and says which card and why. Source note: components/libr2d-bc has no gather_rows or scatter_rows (the KV tier copy ops).

Completion 2026-12-22 (AEDT): none of these follow-ons is required for production, so steps 1 to 7 and the RDNA2 note merged from RSC28 are explicitly dropped as separate work. This close does not check which parts have since landed. The one kept as an idea in the ranked list is step 2, capping RAM restores at the deepest surviving snapshot.

## Change Log

- 2026-12-02T02:28:52.570913+00:00 (created-by): Created by agent
- 2026-12-02T02:29:33.465803+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-22T05:52:36.598403+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:26:03.603676+00:00 (updated-by): Updated: section:notes
- 2026-12-22T08:26:03.912471+00:00 (state-transition): State: pending → completed
