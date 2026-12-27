# Experts first: the KV cache takes what every expert leaves

**Status:** validated
**Plan item:** RSC53/NCK27

## Summary

For a `bc-serve` start of an expert-tiered layout with no stated `kv-cache-tokens` and a lending cache: when every expert, with the
mover's spare slots, fits beside one batch a session (or one stated `max-model-len`), the plan keeps them all on the cards and the cache
takes the rest. When they do not fit, the experts come first and the cache keeps one session. Ranks with equal experts and cache cost are
decided by the common split. Ranks that differ (`expert-split`) are sized each on its own card, and every rank gets all its experts and a
cache for the same token count (NCK27). `kv-cache-priority: kv-first` turns the rule off. A stated `kv-cache-tokens`, a fleet claim and an
engine started without `bc-serve` are as before.

## Outcome

Three starts without `kv-cache-tokens`: `qwen4-tp2-xtx-iq8r` keeps 5120 experts a card resident (was 3833) with 371,992 cache tokens; `flashnext-r9700` gives one session 262,144 tokens; `flashnext-4gpu-no-tail` settles in two measuring rounds at 262,144 tokens. No faults and no refit refusal. Records: `docs/planning/completed/run-serving-configuration/RSC53.md`.

## Detail

No shipped layout changes: those with experts state their cache size, and the others have no experts. When the experts do not fit beside one session, they come first and the cache keeps one session.
