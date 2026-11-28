# RSC17 step 1: per-rank memory ledger, checked against stored start-up measurements

Card-free. No engine was started for this change.

## Finding

The rank record's `required_bytes` and `fixed_bytes` omitted the resident queue scratch and the expert prefetch ring,
which the engine's VRAM budget counts. Both are allocated after the free-memory reading, so adding them counts nothing
twice. One stored Flash-Next start on an R9700:

| Figure | MiB |
|---|---:|
| Recorded required | 32091.3 |
| Queue scratch | 160.0 |
| Expert prefetch | 18.0 |
| Complete required | 32269.3 |
| Measured free | 32382.0 |
| Free less complete required | 112.7 |

Its budget log left 96.76 MiB unclaimed with 96 MiB of headroom. The 112.7 MiB is that headroom, 16 MiB of driver drift
and 0.7 MiB of rounding, so 0.7 MiB is usable beyond the reserve, not the 290.8 MiB the record implied.

## Would any start now be refused?

Every consumer that gates on the record compares required with the measured free memory. The omitted costs were taken
from each stored start's own budget log (the log prints the largest per-card queue figure, so mixed layouts are checked
on the high side). 374 stored measurements had a matching log, giving 429 distinct rank rows; none goes negative.
See `summary.json`.

| Card (PCI) | Scratch + prefetch, MiB | Rows | Least free less required before, MiB | After, MiB |
|---|---|---:|---:|---:|
| 03:00.0 (RX 7900 XTX) | 240 + 0 | 139 | 352.6 | 112.6 |
| 06:00.0 (RX 7900 XTX) | 240 + 0 | 139 | 354.6 | 114.6 |
| 09:00.0 (R9700) | 160 + 18 | 50 | 288.9 | 110.9 |
| 09:00.0 (R9700) | 240 + 0 | 101 | 370.2 | 130.2 |

The last row is from layouts whose log reports the XTX's larger queue figure for all ranks.

Not covered: the new log lines have not been seen from a live start. A measurement carried over from an earlier build
keeps its earlier, smaller figures until it is measured again.
