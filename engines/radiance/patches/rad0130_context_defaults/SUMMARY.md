# rad0130_context_defaults

**Status:** validated
**Plan item:** RSC42

## Summary

A config without max-model-len serves the model's own length (trained, or what YaRN reaches), lowered only when the KV pool cannot hold it; kv-cache-tokens states the cache size in tokens.

## Outcome

Not measured.

## Detail

- A derived length is a ceiling: the KV floor and ceiling are sized by the trained length at most, so what YaRN adds comes only from VRAM nothing else wants.
- A stated max-model-len is served as before. A kv-cache-tokens that does not fit, or is below a stated length, is refused with both numbers.
- A stated amount cuts every rank's pool to what it needs, in whole blocks, after any uneven split; the served limit is rounded down to what the pool pages.
- Generator plugins set their own length during declare and never derive one.
- The measuring start writes the decided length to the rank receipt; the arithmetic is in components/serving/context_limit.h.
