# The KV tiers copy on the step's stream beside the expert prefetch

**Status:** untested
**Plan item:** RSC61

## Summary

Where one rank's expert prefetch is open, the KV tiers copy on the compute stream, one batch beside a step (a flush or a save keeps its size), and open no queue of their own.
With both queues open the decode step was about 4 % slower on qwen4-r9700-iq4r at four requests. Tensor-parallel ranks and engines that hand KV
to another keep their queue. Replies do not change.

Limit: the copies are not claimed to be non-blocking. The host can still wait when the DMA ring is full.
