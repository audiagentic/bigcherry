# rad0152_rum79_queue_pick

**Status:** validated
**Plan item:** RUM79

## Summary

Reuse a spare queue on the least busy compute pipe, with the oldest spare first on a tie.

## Outcome

The engine can place two normal-priority streams on separate pipes. It still creates a queue
only when no spare is available. The first compute context on each card logs its queue ID,
creation parity and the number of other active queues with that parity.

## Detail

Radiance 2.14 uses requested priority to pick a spare. In the three-card 27B probe this
increased the R9700 gap before an ordered launch from about 3.5 to 18 microseconds.
Alternating the 2.14 policy with the 2.13 first-spare policy gave 27.195 and 27.206 ms
per step versus 21.195 and 21.233 ms. The latter restored a 3.48 microsecond gap.

The candidate uses creation parity as a pipe estimate. It counts queues in this process
on the current card and excludes spares. Priority still controls scheduling. The final queue selection restored 27B decode to 21.17 ms per step.
Remove this patch when upstream balances active queues independently of priority.

[Card evidence](../../../../docs/evidence/2026-12-29-rum79-radiance-2140/window.md)
