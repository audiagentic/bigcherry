# The KV tiers copy on the step's stream beside the expert prefetch

**Status:** validated
**Plan item:** RSC61

## Summary

Where one rank's expert prefetch is open, the KV tiers copy on the compute stream, one batch beside a step (a flush or a save keeps its size), and open no queue of their own.
With both queues open the decode step was about 4 % slower on qwen4-r9700-iq4r at four requests. Tensor-parallel ranks and engines that hand KV
to another keep their queue. Replies do not change.

Limit: the copies are not claimed to be non-blocking. The host can still wait when the DMA ring is full.

## Outcome

On `qwen4-r9700-iq4r` at four requests, RAM cache on against off at equal drafts is within -2.6 to +0.7 % a decode step (limit 1.5 %). Known answers 14 of 14 long and short with the cache on. Records: `docs/planning/completed/run-serving-configuration/RSC61.md`.

## Detail

The start log says when the copies go on the step's stream. A restore there records its event and does not wait on it; the executor is closed before the context destroys the compute stream. One layout measured; no layout's RAM cache setting changes.
