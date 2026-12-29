# rad0114_chain_beyond_upstream

**Status:** validated
**Plan item:** RUM66

## Summary

Keep the barrier behind a peer collective when multiple engines share
a card. On an exclusive card allow chained work to launch behind the
collective, as in the 2.11 production build.

## Outcome

Qwen4 IQ8R on two XTX cards recovered 0.42 ms per decode step on 2.12.
See [RUM64 evidence](../../../../docs/evidence/RUM64/README.md).

## Detail

- Apply the same sharing predicate to direct submission and replay.
- Leave the upstream chain length bound and both output heads unchanged.
- A second engine can occupy the wave slots that another rank needs.
  The shared-card barrier prevents that circular wait.
