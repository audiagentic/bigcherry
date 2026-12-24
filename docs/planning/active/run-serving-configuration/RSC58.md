---
id: RSC58
order: 0
plan: run-serving-configuration
state: pending
created-at: '2026-12-24T18:59:55.181520+00:00'
breadth: ''
skill: advanced
created-by: agent
priority: P1
work: M
---

# Make a helper card beat copying overflow experts into the engine card

## Description

Owner, 2026-12-25: get an RX 7900 XTX helper to beat keeping the overflow experts in host memory and copying them into the R9700.

In both arms a GPU runs the experts. "Host memory": the experts are stored in host memory, copied into the R9700 and run there. "Helper": they are stored and run on the other card; each layer's activations go there and the results come back through host memory (the host has no peer-to-peer).

Known (KSR12 step 3, qwen4-r9700-iq4r at 1,048,576 tokens, overflow 2,048 MiB): step at 1 client 11.4 ms host memory, about 14 ms XTX helper with prequeue and combine (18.7 without); tokens a second at 8 clients 868-881 against 652-655; time to first token at 32K 365-370 ms against 521-522. The XTX kernel takes about 0.1 ms a call, so the loss is mostly hand-over and waiting. That split comes from old traces and has not been measured directly, and the copy path's own timing has not been traced.

## Steps

1. Deeper analysis and design (bigcherry-3): items 1 to 3 and 5 above, written into this item with predicted savings; ask bigcherry-4 for any card runs needed.
2. Review of the design and the owner is told the predicted result before any build.
3. Implement the changes predicted to pay, smallest first; each with its own before and after.
4. Compare again on the KSR12 layout and on one Flash-Next layout.

## Detailed Solution & Technical Design

Analyse before any code.

1. Timeline of one layer in both arms, from one traced run each: when the engine starts and ends each dispatch, when the request is published, taken, finished and seen; for the copy arm, when each expert copy starts and ends and whether the engine ever waits on it. Name what is on the critical path.
2. The floor of the helper path: a kernel that takes no time, with 1 and 8 clients. If the floor is above the copy arm, say which part of the hand-over sets it.
3. Ways to take the wait off the critical path, each with a predicted saving from the timeline: publish earlier and merge later (the same idea as the RSC56 P5 review); work queued ahead in the lane in use (RSC56 section 15 step B); late start of large requests (RSC54); the helper's counter copy (RSC57); fewer or larger hand-overs per layer; which experts the helper holds (most used against least used).
4. Where helpers start to win as the overflow grows: host memory against XTX helper at three sizes, 1 and 8 clients (asked of bigcherry-4 with the KSR12 rerun).
5. State whether the result carries to Flash-Next layouts, where helpers hold far more.

Not in scope: peer-to-peer designs, new compute kernels (KSR12 owns the RX 6900 XT grid fix), production layout changes.

## Code Samples & Guidance



## Files



## Validation

Same build, settings and prompts in both arms, order host, helper, helper, host: step time at 1 client, tokens a second at 8, time to first token at 32K, engine wait per call and helper kernel time per call. Replies unchanged; no layout that does not use helpers changes.

## Effort & Risk



## Standards



## Acceptance Criteria

- [ ] A measured per-layer timeline of both arms
- [ ] The helper path's floor measured
- [ ] Each proposed change has a predicted saving and, if built, a measured one
- [ ] Either the XTX helper beats the copy arm on step time and 8-client throughput with no regression elsewhere, or the part of the hand-over that prevents it is named with its cost and the owner decides

## Notes



## Change Log

- 2026-12-24T18:59:55.181520+00:00 (created-by): Created by agent
- 2026-12-24T19:00:06.097265+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria
