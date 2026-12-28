# rad0144_rsc53_experts_first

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

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: qwen4-tp2-xtx-iq8r (two cards, experts and cache lending), started without kv-cache-tokens.
Model: flashnext-r9700 (experts in host memory), started without kv-cache-tokens.
Model: flashnext-4gpu-no-tail (experts in host memory with helpers), started without kv-cache-tokens.
Mechanics: component tests and the plan memory host tests pass on main with the patch.
Activation: qwen4 keeps 5120 experts a card resident (3833 before) with 371,992 cache tokens and a host pool of the 485 MiB token embedding only; flashnext-r9700 gives one session 262,144 tokens (host pool 41.69 GiB); flashnext-4gpu-no-tail settles in 2 measuring rounds (pool 15861 then 19349 MiB) with owner map 9002/9001, 262,144 tokens and 1.07 GiB of experts from host.
Identity: the patch changes only how the start divides memory; no kernel computes differently. 0 faults and 0 refit refusals in the three starts.
A/B: a sizing default, no speed claim. Of the shipped layouts `nemochonk-tp3-xtx` states no cache size and goes from 2,665,024 to 2,674,912 tokens; the other layouts with experts state theirs. That measurement predates the NCK23 spill rule. docs/planning/completed/run-serving-configuration/RSC53.md

Unequal ranks and `kv-cache-priority` (NCK27): docs/evidence/2026-12-27-nck27/README.md.
