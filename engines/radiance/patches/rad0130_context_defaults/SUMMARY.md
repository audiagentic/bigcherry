# rad0130_context_defaults

**Status:** validated
**Plan item:** RSC42/RSC55

## Summary

A config without max-model-len serves the model's own length (trained, or what YaRN reaches), lowered only when the KV pool cannot hold it; kv-cache-tokens states the cache size in tokens.

## Outcome

On the cards: an omitted length serves the model's own (Glimmer 1,048,576; Flash-Next 262,144); 27B with `yarn:4` serves
the 910,416 its KV pool holds, and a restart reuses the plan. `kv-cache-tokens: 500000` serves that and frees 4.8 GiB on
each XTX; too large a value is refused with the number that fits. Four configs that state their length are unchanged,
and their stored-plan key is the same with and without this patch. Not run: a start from a plan an older build stored.

## Detail

- A derived length is a ceiling: the KV floor and ceiling are sized by the trained length at most, so what YaRN adds comes only from VRAM nothing else wants.
- A stated max-model-len is served as stated while the cache holds it. A kv-cache-tokens that does not fit is lowered to what fits, and a length above the cache is lowered to it (RSC55), each logged as `setting lowered:` and listed in the start report; only a cache under one block is refused.
- A stated amount cuts every rank's pool to what it needs, in whole blocks, after any uneven split; the served limit is rounded down to what the pool pages.
- Generator plugins set their own length during declare and never derive one.
- The measuring start writes the decided length to the rank receipt; the arithmetic is in components/serving/context_limit.h.
- A stored derived limit is not lowered when a changed expert ranking later refits a smaller KV pool.
