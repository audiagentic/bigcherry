# rad0143_rsc61_kv_on_step

## Summary

Where one rank's expert prefetch is open, the KV tiers copy on the compute stream, normally one batch beside a step (a flush or a save keeps its size), and open no queue of their own.
With both queues open the decode step was about 4 % slower on qwen4-r9700-iq4r at four requests. Tensor-parallel ranks and engines that hand KV
to another keep their queue. Replies do not change.

## Outcome

Validated on the promotion evidence below.

## Detail

### Prompt writeback

With overlap or copy-all on the compute stream, a known prompt step without a running decoder can stage up to two
steps of remaining admitted input, rounded up to whole staging batches and capped by the remaining
input and existing staging capacity. A pending transfer may still occupy the next poll. Rounding up
lets copies catch up even then. The normal single batch remains the minimum budget. Mixed, unknown
and decode steps keep that budget. No extra stream, cache allocation or configuration is needed.

Run `bc_kv_cache_carousel lookahead` to compare the two budgets with every other prompt poll unavailable.
At 512 entries per step and 294 per staging batch the four-batch limit is 1,176 entries. In the host
simulation the number of waits fell from 171 to zero with 1,216,000 reused tokens in both runs.
The simulation models entry counts and omits recurrent snapshots. It cannot predict user latency.

### Promotion record

Tier: profile-evidence

Model: qwen4-r9700-iq4r (R9700 engine, experts all on the card): 4 clients, RAM cache off, on, on, off.
Model: flashnext-r9700 (experts in host memory): 1, 4 and 8 clients, RAM cache return and pause starts, known answers.
Model: flashnext-4gpu (experts in host memory, four cards with helpers): 1, 4 and 8 clients.
Mechanics: lane build and component tests pass; the engine core memory tests, built host-only, pass 294 cases including the two new ones (where the copies go; the same bytes on the step's stream).
Activation: the start log says the copies go on the step's stream in the cache-on starts on the new build. RAM cache return: 15984 copies checked, 0 failed, reply after return identical to the old build and to cache off.
Identity: known answers on flashnext-r9700 with the new build and the RAM cache on: 14 of 14 long and 14 of 14 short, 0 faults. The patch changes which stream copies on, no kernel computes differently.
A/B: qwen4-r9700-iq4r, 4 clients, five repeats a start, RAM cache on against off at equal drafts: +0.7 % a step at 0.32 ms a draft (slope set beforehand), -0.6 % at 0.24 (fitted), -2.6 % at 0.12; limit 1.5 %; one of the two cache-on starts alone reads +1.6 % at 0.32. Before the patch the cache cost about 4 % there. Tokens/s were 1.8 % lower with fewer drafts. Old against new build, cache on, decode ms per step (lower is faster), median of 3 rounds: flashnext-4gpu 1/4/8 clients +0.8/+0.1/-0.4 %, flashnext-r9700 +0.1/-7.6/+0.0 %. The -7.6 % is not claimed as a gain: it comes from the third round alone (102.5 to 91.2 ms at equal drafts), and rounds one and two are equal (122.9 to 122.8, 94.1 to 94.7). Return to first token 2.06 to 2.14 s (+3.8 %, one start each). Not claimed to be non-blocking: the host can still wait when the copy ring is full. No layout's RAM cache setting changes. docs/planning/completed/run-serving-configuration/RSC61.md
