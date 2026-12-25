# Clearing the prefix cache: the loss, the freeze and what clearing on demand costs (RSC60)

CPU only, 2026-12-25. The cache code of the composed 2.13.0 source with the production patches, one thread, no card. The card numbers below come from the RSC58 runs on qwen4-r9700-iq4r with its RAM cache off.

[clearing_bench.cpp](clearing_bench.cpp) prefills prompts in chunks of 2,048 tokens with a snapshot after each (96 slots) and four-token entries. Its pool is 1,047,552 tokens; the layout's is 1,048,644. It runs today's rule (a quarter of the pool is cleared after each request) and a rule that clears only when a chunk does not fit. [results.txt](results.txt) has two runs of each build.

## The loss

| | Card | This program |
|---|---:|---:|
| Long conversation | 952,872 | 952,872 |
| Found again after a 54,148-token request, today | 655,360 | 655,360 |
| Found again, clearing on demand | not run | 952,320 |

## The freeze

Collecting the unusable end of a conversation takes time with the square of its length.

| Unusable entries | Current code | With the fix |
|---:|---:|---:|
| 7,915 to 8,040 | 1.7 to 1.8 s | under 20 ms |
| 14,064 | 5.5 s | not hit |
| 19,696 | 11.2 s | not hit |
| 38,600 to 40,904 | 51 to 61 s | 25 to 26 ms |

2.49 times the entries take 6.26 times as long (2.49 squared is 6.19). The rows for 14,064 and 19,696 entries come from an earlier run of the same program with a pool of 1,178,624 tokens. The number collected at once varies between runs because sweeps start on a clock, and this program has no GPU time between its steps.

The fix is in [RSC60](../../planning/active/run-serving-configuration/RSC60.md). With it, two of the runs cleared exactly the entry counts of the current code (1,013,489 at this pool size, 981,760 at the larger one).

Signs of it on the card, from file times and the engine log:

| Run | From before the 54K request to the bench's result | The request | Rest |
|---|---:|---:|---:|
| Full cache, XTX helper | 14.3 s | 6.5 s | 7.8 s |
| Full cache, RX 6900 XT helper | 32.8 s | 25.1 s | 7.7 s |
| Empty cache, XTX helper (three requests) | 7.8 s | 7.6 s | 0.2 s |

19,244 entries were collected in the first two. The match in size is strong but the scan itself was not timed on the card.

## The cost of clearing on demand

Scheduler time a chunk, with the fix, 54K prompts on a full pool: median 0.14 ms against 0.02 ms, 99th percentile 0.2 ms, slowest 9.6 ms. Six prompts of 620K tokens: slowest step 12 ms against 26 ms with today's rule.

## Limits

- One request at a time. Several waiting requests are left to the scheduler's own tests.
- The RAM cache is off throughout.
- GPU work, lent memory and decode speed are not part of it.

## Both rules side by side (PR 2)

[clearing_rules.cpp](clearing_rules.cpp) is the program above with the real condition (`bc_keeps_copies`), many prompts and eight prefilled side by side; output in [clearing_rules.txt](clearing_rules.txt). CPU only; the request scheduler is not part of it: it shows room and the cache's own time, not preemption order.

| Case | Old rule | New rule |
|---|---:|---:|
| Long conversation found again, of 952,872 tokens | 655,360 | 952,320 |
| 200 prompts of 60 % of the pool | all finish, median step 26 us, slowest 41 ms | all finish, median step 145 us, slowest 51 ms |
| Eight prompts of 54K side by side on a full pool, ten rounds | no chunk without room, slowest 15 ms | no chunk without room, slowest 20 ms |
| Eight prompts of 125K, the same | no chunk without room, slowest 13 ms | no chunk without room, slowest 11 ms |
