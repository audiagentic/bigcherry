# Three-card Glimmer with BF16 keys and INT8 values

Two leased starts on 27 December 2026 used the stock build
`092e95c3a99ce8f0d98dd1b27e40e038/ba2e7a26ab2b6b93de10faaa67c92b3b`.
Run bc-serve with [the three-card layout](../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml)
and a private port. The two XTXs and R9700 own 8/8/16 query heads.
These first two starts used eight pieces above the default threshold and omitted the GLM15 6a low-piece setting. Coded exchange stayed off.

Both a fresh measurement and a stored-plan restart reported **2,428,464 shared tokens**
across eight sessions, limited to 1,048,576 per request. The ranks allocated
11.84, 11.84 and 11.88 GiB respectively for the same shared positions.
The two-card 16/8 layout previously measured 1,567,472 tokens.
These are allocation figures. Long-context accuracy was checked only at the lengths below.

At temperature zero with thinking disabled, place a code word halfway through a sequence of numbered shelf records.
Ask for the code word, then ask separately for 150 consecutive integers.
All eight replies stopped normally. The long replies contained the expected word and each short reply began with all 150 integers in order.
Neither engine log reported a device fault.

| Start | Cold prompt tokens | Code word | Integer range |
|---|---:|---|---|
| Fresh | 28,508 | marigold | 101–250 |
| Fresh | 28,506 | lantern | 201–350 |
| Fresh | 28,506 | quartz | 301–450 |
| Replay | 33,084 | marigold | 101–250 |

The replay prompt had zero cached tokens and took 14.37 seconds to the first token.

## Final production settings

A third, fresh start used the GLM15 6a exchange settings behind the quoted
three-card timings, `ts_pieces=8,ts_pieces_low=2,ts_pieces_min=524288`.
The engine confirmed two pieces below 524,288 elements and eight from that
point up. This requires 2130.5.0. All ranks again reported 2,428,464 tokens.
All three retrievals and all three integer sequences passed with no device
faults. The cold prompts contained 33,084, 33,082 and 33,082 tokens and took
13.55, 12.74 and 12.69 seconds to first token. Recapturing the graph from
this start reproduced all 56 recorded XTX bands.

## Throughput cost

[GLM15 steps 6b and 6g](../../planning/completed/run-glimmer-tp3/GLM15.md) measured
35.0 vs 38.1 ms per decode step with four busy clients and 53.6 vs 59.5 ms with eight
(two vs three cards, 16/8, different builds). The earlier 6g workload compared
two-card 16/8 with three-card INT8 and measured 512 vs 444 aggregate tokens/s at four
and 624 vs 538 at eight. That three-card INT8 run took 59.9 ms at eight.
These are historical comparisons. The starts above check capacity and correctness only.
