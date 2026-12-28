# Experts first: the KV cache takes what every expert leaves

**Status:** validated
**Plan item:** RSC53/NCK27/NCK23

## Summary

With no stated cache size, an expert-tiered model that can lend cache space keeps every expert resident when it fits.
If a rank falls short and the ranks own whole experts, `expert-split-fit: spill` tries one redistribution in pairs.
It keeps the new split only if fewer experts need host memory or the same number fit with more cache tokens.
`fixed` keeps the original owners. Both modes reserve mover slots and try to keep a prompt chunk per session
or the stated model length, whichever is larger. With no stated length, if that floor cannot fit, the engine
retries with one chunk for the whole cache and warns about the reduced context.
Quality runs and standalone engine starts size eligible ranks separately too. Only a measuring start through
`bc-serve` can compare a new split. Helper layouts keep the previous all-or-nothing rule. Stated pools and
`kv-cache-priority: kv-first` skip redistribution.

## Outcome

Three starts without `kv-cache-tokens`: `qwen4-tp2-xtx-iq8r` keeps 5120 experts a card resident (was 3833) with 371,992 cache tokens; `flashnext-r9700` gives one session 262,144 tokens; `flashnext-4gpu-no-tail` settles in two measuring rounds at 262,144 tokens. No faults and no refit refusal. Records: `docs/planning/completed/run-serving-configuration/RSC53.md`.

## Detail

The stored plan is keyed by the configured split and mode. A winning override is recorded separately.
The engine pairs cards before applying that override and verifies the resulting counts against the declared weights.
A replay uses the chosen ownership without repeating the comparison. The host pool is sized after the split settles.
