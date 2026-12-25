---
id: ENG21
order: 0
plan: tuning-radiance-engine
state: superseded
created-at: '2026-12-16T14:06:30.588405+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-1
work: M
priority: P1
---

# Shorten the per-layer helper hand-off on Flash-Next

## Description

Each Flash-Next layer that has a remote expert publishes work to the helper cards, waits, and adds their results back. The rows are few, so the cost is latency (host-memory round trips and kernels that run as one block), not bandwidth. The last split (docs/evidence/2026-12-15-flashnext-step-split) put it at about 137 us a layer, about 6.6 ms a step, and predates the parallel merge (PR 2977) and the one-group-per-helper route mark (PR 2979); the owned W4 small-row form also changed helper compute since. This item owns reducing that cost. Related: RHP26 (layer-aware placement), HL02 (CPU push laboratory), ENG01 (critical path across loads), docs/design/radiance-speed-slices-20261216.md.

## Steps

1. Re-measure first: one profiled Flash-Next four-card run on the current release, on the stored plan. Split per layer: publish, route mark, wait for helpers, add rows, helper compute, round trip. Record under docs/evidence. No change below starts before this split exists. Owner: lead (card window, production stop).
2. Publish: one system fence for all helper headers and one routes pass instead of one per helper (read from source; about 0.7 ms a step expected, unmeasured). Card microbench first, bit-identical proof, then a component change. Card-free part: bigcherry-2; card run: lead. Do only if step 1 still shows publish as a material part.
3. Two-phase publish: send the layer activation when the hyper-connection read ends and commit the routes later. Write the design with the expected overlap taken from the step 1 split before any code.
4. Layer-aware placement: reopen RHP26 only if step 1 shows a large fixed cost per handed-off layer and a layout exists where whole layers can stay local.
5. CPU push into the cards: only if step 1 shows the wait or the add is bound by cards pulling from host memory; the experiment belongs to HL02 and is not duplicated here.

Closed, do not retry without new evidence: chaining the hand-off kernels into one launch; a larger helper share for Qwen4.

6. From ENG01 (superseded 2026-12-24), on flashnext-4gpu: six prompts of about 900 tokens at once, time to the last first token, with captures. Take it in the next card window of this item.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files



## Validation

Step 1 split recorded with the release, layout and load. Each change: bit-identical output on a card microbench, then an alternating old/new Flash-Next run on a stored plan in one session, decode and prefill reported separately; no regression.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] Current per-layer hand-off split recorded.
- [ ] Each option above is shipped, or closed with the measurement that closed it.
- [ ] No Flash-Next decode or prefill regression against the release the split was taken on.

- [ ] The six-prompt test of step 6 is recorded.

## Notes

2026-12-17, step 1 done (docs/evidence/2026-12-17-flashnext-handoff-split): wait 90.9 us a layer, mostly helper compute (115-122 us) with a 10-14 us round trip. Step 2: one publish fence saves 5.2-5.5 us a layer on the bench, bit-identical: about 0.25 ms a step (not the 0.7 ms first written); do it, it is small and proven. Step 5 (CPU push): closed for this cost, transfer is not the bound. Step 4: not reopened, every layer still waits. Next: step 3 design (publish the activation before the routes), and the helpers' own small-lane compute time.

2026-12-19 transfers (full text in completed/). From RAD43: build the per-stage harness first and record a tail small-row stage table on captures. From VTP55: its launch and sync table, the rule that a change ships only with a flashnext-4gpu step gain above the seed spread (else NO-GO with the table), and its transferred RAD28 (mapped_direct against VRAM reduction plus DMA), RAD29 (wave-aggregated prefix scan) and RAD54 candidates with their gates. The private helper lane VTP55 targeted is gone, so re-check each candidate against the native path.

2026-12-25, superseded. Step 1 is recorded, step 2 is in the code (one system fence for all helpers, moe_mailbox_ops.hip), steps 4 and 5 were closed by step 1. Step 3 (send the activation before the routes) was not designed; the hand-over at every load is RSC56 section 15. The six-prompt test of step 6 was not run and is dropped.

## Change Log

- 2026-12-16T14:06:30.588405+00:00 (created-by): Created by bigcherry-1
- 2026-12-16T14:06:47.484035+00:00 (updated-by): Updated: section:description, section:steps, section:validation, section:acceptance_criteria
- 2026-12-16T14:20:58.799188+00:00 (updated-by): Updated: section:notes
- 2026-12-19T07:39:17.112343+00:00 (updated-by): Updated: section:notes
- 2026-12-24T08:13:00.804174+00:00 (updated-by): Updated: section:steps, section:acceptance_criteria
- 2026-12-25T10:19:10.807319+00:00 (updated-by): Updated: section:notes
- 2026-12-25T10:19:33.862641+00:00 (state-transition): State: pending → superseded
