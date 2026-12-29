# rad0150_rum79_exchange_park

**Status:** validated
**Plan item:** RUM79

## Summary

Park and restore exchange scratch across every provider used by an engine. On a failed restore, return earlier providers to the parked state before retrying.

## Outcome

A model on mixed cards can release scratch in both exchange libraries. The engine counts each handle once.

## Detail

Radiance 2.14 selects the first complete set of hooks. Each library keeps its own scratch cache.
The host tests exercise the hooks and retry logic. Before promotion, switch away from the 27B
three-card layout and back, check memory released per card and verify equal replies.
