# How many snapshots the conversation cache needs

30 December 2026, [RSC44](../../planning/completed/run-serving-configuration/RSC44.md). Card-free replays, no model started.

**Result.** The 27B runs out of snapshots before it runs out of cached text. Twice as many (144, 12.2 GiB more RAM) save 23 % of the recomputed prompt tokens with many long conversations and 33 % in mixed use. A busy coding session gains 1 %. A larger RAM cache instead gains less, and nothing in mixed use. Flash-Next gains 9 and 33 % the same way for 8 GiB, but only if that RAM is free; taken from its RAM cache, it loses with many long conversations.

A returning conversation can continue only from a snapshot. If its snapshot is gone, its cached text is of no use.

## Method

[traffic.py](traffic.py) makes three kinds of traffic with the lengths of known sessions, seed 1. No real text is in it. The [replay tool](../2026-12-30-rsc67-cache-replay/README.md) plays each through the real cache code with the 27B production sizes: 931,504 tokens on the cards, a RAM cache of 1.5 times that, 72 snapshots.

| Traffic | Contents | Requests |
|---|---|---:|
| Coding | five agents, 6 hours | 5,709 |
| Mixed | two agents, 40 chats, 260 single questions, 14 hours | 9,576 |
| Many long | 16 long conversations, one agent, 60 single questions, 14 hours | 3,877 |

The table gives prompt tokens that had to be computed again or for the first time, in millions. Less is better.

## Snapshots, RAM cache unchanged

| Snapshots | RAM for them, 27B | Coding | Mixed | Many long |
|---:|---:|---:|---:|---:|
| 36 | 6.1 GiB | 19.1 | 73.6 | 149.6 |
| 72 (today) | 12.2 GiB | 19.0 | 49.2 | 76.4 |
| **144** | **24.4 GiB** | **18.7** | **33.1** | **59.2** |
| 288 | 48.8 GiB | 18.2 | 25.5 | 56.5 |
| 1,000 | 169 GiB | 17.7 | 24.1 | 53.5 |

## The same total RAM, 27B

More snapshots, less RAM cache, 77.5 GiB together.

| Snapshots | Mixed | Many long |
|---:|---:|---:|
| 72 (today) | 49.2 | 76.4 |
| 108 | 39.3 | 69.0 |
| 144 | 33.1 | 74.8 |
| 216 | 28.7 | 91.0 |
| 288 | 32.4 | 114.3 |

## Size of the RAM cache, 72 snapshots

| RAM cache against card cache | Coding | Mixed | Many long |
|---:|---:|---:|---:|
| 0.5 times | 29.3 | 49.3 | 141.1 |
| 1 | 18.9 | 49.2 | 96.7 |
| 1.5 (today) | 19.0 | 49.2 | 76.4 |
| 2 | 18.8 | 49.2 | 70.3 |
| 3 | 18.7 | 49.2 | 69.0 |

## Flash-Next proportions

The same traffic with Flash-Next's ratio of RAM cache to card cache and its snapshot size.

| Snapshots | RAM cache | Mixed | Many long |
|---:|---|---:|---:|
| 72 (today) | today's | 49.2 | 93.8 |
| 108 | smaller, same total | 39.3 | 114.7 |
| 144 | smaller, same total | 37.9 | 144.4 |
| 144 | today's, 8 GiB more in total | 33.1 | 85.1 |

## Overlap against copy-all, today's sizes

| | Coding | Mixed | Many long |
|---|---:|---:|---:|
| Overlap, tokens computed | 19.0 | 49.2 | 76.4 |
| Copy-all, tokens computed | 18.5 | 49.2 | 81.8 |
| Overlap, waits for copies | 34 | 0 | 46 |
| Copy-all, waits for copies | 0 | 0 | 597 |

Overlap stays the right default.

## Limits

- Made-up traffic, one seed. Differences of a few per cent mean nothing; the choice above rests on 23 and 33 %.
- The tool prints "not usable for a decision" for these files. It compares with the reuse written in the file, which is a guess here. The arms are compared with each other, not with that guess.
- Between 0 and 119 requests of a run were not finished and their tokens are missing. The weak arms have the most, so they look better than they are.
- Tokens, not seconds. The replay leaves out copies in idle gaps and loans of expert memory.
- Flash-Next was played with the 27B's traffic and card cache. Qwen4 and Glimmer were not played.
