# rad0144_rsc53_experts_first

## Summary

For a `bc-serve` start of an expert-tiered layout with no stated `kv-cache-tokens` and a lending cache: when every expert, with the
mover's spare slots, fits beside one batch a session (or one stated `max-model-len`), the plan keeps them all on the cards and the cache
takes the rest. When they do not fit, the experts come first and the cache keeps one session. Ranks with equal experts and cache cost are
decided by the common split. Ranks that differ (`expert-split`) are sized each on its own card, and every rank gets all its experts and a
cache for the same token count (NCK27). `kv-cache-priority: kv-first` turns the rule off. A stated `kv-cache-tokens`, a fleet claim and an
engine started without `bc-serve` are as before.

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
A/B: a sizing default, no speed claim. Of the shipped layouts `nemochonk-tp3-xtx` states no cache size and goes from 2,665,024 to 2,674,912 tokens; the other layouts with experts state theirs. When the experts do not fit beside one session they come first and the cache keeps one session. docs/planning/completed/run-serving-configuration/RSC53.md

Unequal ranks and `kv-cache-priority` (NCK27): docs/evidence/2026-12-27-nck27/README.md.
