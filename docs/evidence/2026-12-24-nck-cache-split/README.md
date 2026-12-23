# NemoChonk: why a larger cache costs speed, and whether it has to

Moving 58 experts a layer from the R9700 to each XTX (split 222/222/68 instead of 164/164/184) raises the shared BF16 cache from 1,243,872 to 2,324,592 tokens. The [measured cost](../2026-12-23-nck22-matrix/capacity.md) is 5% more time a decode step with one client and 11% with eight.

**Result.** The slowest card gets 25 to 29% more expert work, because experts are assigned by number and not by use. Assigning them by use removes that in this estimate. No card was used, and the estimate covers expert work only, not a full step.

## Method

[split.py](split.py) replays expert choices recorded from the shipped three-card layout on benchmark conversations with 1, 4 and 8 clients. For each batch it adds up the expert calls on each card, times the measured cost of one call: 7.12 and 6.98 microseconds on the two XTX, 5.84 on the R9700 ([source](../2026-12-23-nck22-heat/README.md)). The slowest card sets the time. The assignment by use was fitted on one part of the recording and scored on the other.

Mean expert work on the slowest card, microseconds a layer:

| Split | Assignment | 2 to 4 rows | 5 to 16 rows | 17 to 32 rows | Prefill, over 32 rows |
|---|---|---:|---:|---:|---:|
| 164/164/184 | by number, as shipped | 115 | 290 | 531 | 22,491 |
| 164/164/184 | by use | 109 | 265 | 499 | 20,870 |
| 222/222/68 | by number | 144 | 365 | 681 | 28,989 |
| 222/222/68 | by use | 114 | 268 | 527 | 22,970 |

With 222/222/68 and assignment by use, the 68 experts a layer on the R9700 take 30 to 37% of the calls, against 13% by number.

## Limits

- Both parts of the recording come from the same kind of conversations. Other text may use other experts, and then part of the gain is lost.
- An [earlier trial](../2026-12-23-nck22-heat/README.md) with the shipped split and assignment by use saw 2% less prefill time and no change in decode step time. So work outside the experts can hide small differences.
- Changing which card holds an expert changes rounding and can change routing near ties. Quality needs its own test.
