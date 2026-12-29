# Glimmer exchange with short drafting

Coded exchange improved throughput on eight concurrent code reviews by **2.48% and 6.03%** in opposite launch orders. The cold 32K prompt showed no repeatable gain. The trade-off is 2,064 fewer shared cache tokens (0.085%) and more pinned host memory. The production Glimmer layout adopted the coded setting on 29 December 2026.

## Served check

Radiance 2130.9.0, two XTX cards and an R9700, stock power, fresh plans under exclusive build and GPU leases. A used the production glimmer15-tp3-iq8r-bf16i8 layout at `14645305e` with a private port and explicit stock power. B added only `ts_coded_min=524288` to the all-reduce pin. The first B launch confirmed initialization and stopped at the capacity check inherited from the 27B trial. B1t repeated it for timing. All timed starts answered 17 + 25 with 42. All three ranks reported coded3 on each B start.

Each start served one uncached 32,768-token prompt with one output token, then three alternating rounds of code review and easy number prompts. Each round used eight clients, 256 output tokens each, greedy with EOS ignored. Prompt hashes matched across starts and cached tokens were zero. The first pair's gain was smaller than the three-round range, triggering the reverse pair. Columns after cold time show medians across rounds. [Individual rounds and counters](rounds.csv) include wall time, pure decode step time and total output divided by pure decode steps.

| Launch | Cold s | Code tok/s | Code prompt and mixed steps, s | Easy tok/s | Easy decode ms/step |
|---|---:|---:|---:|---:|---:|
| A1 | 13.571 | 142.64 | 7.451 | 818.49 | 36.382 |
| B1t | 13.498 | 146.18 | 6.970 | 821.31 | 36.284 |
| B2 | 13.487 | 152.95 | 6.826 | 820.41 | 36.341 |
| A2 | 13.481 | 144.26 | 7.521 | 822.03 | 36.183 |

Code review used 13,186 prompt tokens in seven steps with prefill and 247–309 pure decode steps. Only 2.2–2.8% of steps could benefit, but those seven took about half the time. Subtracting decode from total engine time gives 6.46% and 9.25% less time in those steps. Decode step counts varied, so throughput alone cannot attribute the full gain. Easy rounds had 120 prompt tokens across two steps with prefill and 65–81 pure decode steps. Easy decode changed by −0.27% and +0.44%. Cold time changed by −0.54% and +0.05% across 16 prefill steps each.

Wall time less pure decode time ranged from 7.41 to 7.55 s in all six A code rounds and 6.74 to 7.01 s in all six B rounds. The ranges do not overlap. The mean fell 7.8% even though B averaged 274 decode steps against 269 for A.

The threshold is **elements**. At width 6,656 the first eligible trunk message has 79 rows. Eight clients with three drafts each verify at most 32 rows. Overlapping exchanges are ineligible. This release does not count actual coded dispatches, so the prefill step count is an upper bound.

Shared capacity fell from 2,428,464 to 2,426,400 tokens. Across three ranks and six slots per rank, the 2,048-row exchange alone grew from 468 to about 823 MiB pinned. Including the two smaller BF16 instances, B logged 11,060,544 + 287,540,544 + 5,113,152 bytes per rank, about 869 MiB total versus about 501 MiB from the baseline slots. These are exchange buffers only.

## Decode work

The [separate grid benchmark and bounds](grid.md) include the 2140.0.0 repeat. Eight blocks and eight pieces won at 32 and 36 rows in the grid. The exact 32-row setting did not pass the serving screen.
