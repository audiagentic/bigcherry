# rad0130_context_defaults

## Summary

A config without max-model-len serves the model's own length (trained, or what YaRN reaches), lowered only when the KV pool cannot hold it; kv-cache-tokens states the cache size in tokens.

## Outcome

Validated on the promotion evidence below.

## Detail

Context length and KV cache size defaults (RSC42). See SUMMARY.md.

### Promotion record

Tier: profile-evidence

Model: Qwen3.8-27B IQ8R TP3 (two XTX plus R9700).
Model: Glimmer 1.5 IQ8R TP2 (two XTX); Flash-Next on four GPUs.
Mechanics: Applies to the 2.12 release chain; lane build of main at 47ab14453 with experiment context-defaults; length, clamp and refusal arithmetic covered by bc_context_limit_test and the serving component tests.
Activation: With max-model-len omitted, Glimmer serves 1048576 and Flash-Next 262144 (the model's own). Qwen3.8-27B with rope-scaling yarn:4 and no length serves 910416, what the KV pool holds; a second start reuses the stored plan at the same limit. kv-cache-tokens 500000 serves 500000 and cuts the pool from 11.56 to 6.76 GiB on each XTX; 900000000 is refused, naming the 925440 that fit.
Identity: With the length stated, main and the experiment build give the same limit, KV capacity, VRAM split and 32-token greedy reply on qwen27b-tp3-q8 (110528 tokens), qwen27b-2xtx (49152), glimmer15-tp2-xtx-iq8r (1573232) and flashnext-4gpu (1414044). Flash-Next with the length omitted has the same KV capacity as with it stated.
A/B: Same build pairs, one start each, no throughput comparison. Not run: reuse of a plan stored by an older build. Known limit: a stored derived limit is not lowered when a changed expert ranking later refits a smaller KV pool; every shipped config states its length, so none is affected.
