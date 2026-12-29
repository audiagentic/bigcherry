# rad0150_rum79_exchange_park

**Status:** validated
**Plan item:** RUM79/RUM86

## Summary

Park and restore exchange scratch across every provider used by an engine. On a failed restore, return earlier providers to the parked state before retrying.

## Outcome

A model on mixed cards can release scratch in both exchange libraries. The engine counts each handle once.

## Detail

Radiance 2.14 selects the first complete set of hooks. Each library keeps its own scratch cache.
The host tests exercise the hooks and retry logic. On the three-card 27B, a park frees the
exchange memory of all three cards, where release 2140.0.0 keeps the R9700's 12.18 MiB, and greedy
answers are identical after the resume. A switch away and back with the second model running was
not measured: that model never loaded in the fleet. That path rests on the source (restore writes
the new addresses into the live record each launch reads, recorded passes are dropped before a
park, and each call touches only its own model's records).

[Card evidence](../../../../docs/evidence/2026-12-30-rum86-exchange-park/README.md)
