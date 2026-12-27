# The expert prefetch idles while there is nothing to fetch

**Status:** validated
**Plan item:** RSC61

## Summary

While every expert this card computes itself is on the card, the next-layer expert prefetch makes no prediction and puts nothing on its queue;
when one leaves the card it goes on where it was.
Layers passed that way count toward its rest like predictions of which nothing was used, so the rest comes when it did before. Its queue parks a barrier at every routed layer, which slows a compute
queue that shares its pipe: on qwen4-r9700-iq4r a start was 53 % slower in its first prompts with nothing to fetch (RSC61). Replies do not change.

The [remote engine helpers](../../components/moe-remote/engine/core/place/) now carry the remote prefetch checks. This patch maintains the upstream integration.

## Outcome

On `qwen4-r9700-iq4r` with the RAM cache on: no slow start in 8 starts, and 4 and 8 client step times match the release at equal drafts (-1.30 to +0.50 %). The pooled rule as first written was missed when load starts at 4 clients. Records: `docs/planning/completed/run-serving-configuration/RSC61.md`.

## Detail

Closed layers are counted into the prefetch's judging window, so it is judged and rests at the same pass as before. A window without any prediction puts nothing on the prefetch's queue. Experts held by helper cards do not count as off the card. Where experts are always off the card, nothing changes.
