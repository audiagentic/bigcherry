# Experts first: the KV cache takes what every expert leaves

**Status:** untested
**Plan item:** RSC53

## Summary

For a `bc-serve` start of an expert-tiered layout with no stated `kv-cache-tokens`, a lending cache and equal experts on every rank: when
every expert, with the mover's spare slots, fits beside one batch a session (or one stated `max-model-len`), the plan keeps them all on the
cards and the cache takes the rest. When they do not fit, the experts come first and the cache keeps one session. A stated
`kv-cache-tokens`, uneven ranks, a fleet claim and an engine started without `bc-serve` are as before.
