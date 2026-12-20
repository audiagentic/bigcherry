# rad0113_aql_chain_exclusive_card

**Status:** untested

## Summary

Launches chain as on 2.10.1 on a card one engine uses: no residency budget, and the barrier behind a peer collective only on a shared card.

## Outcome

Part of the scratch 2.11.0 build that recovered decode time; not measured on its own.

## Detail

- Upstream added the budget so blocks that spin cannot starve an upstream chained kernel or collective. Removing it needs a hang soak before release.
