# RSC72 production A/B/B/A

Stock power on the production layout, installed 2140.0.0 for A and the repaired planner and helper on the same engine and kernel libraries for B. Each arm started and stopped cleanly.

| Measure | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Easy, 1 client, ms/step (tokens/step) | 18.77 (2.88) | 18.58 (3.20) | 18.67 (3.20) | 18.76 (2.88) |
| Easy, 4 clients, ms/step (tokens/step) | 31.62 (10.67) | 29.45 (10.89) | 29.48 (10.89) | 31.64 (10.67) |
| Easy, 8 clients, ms/step (tokens/step) | 48.99 (19.88) | 44.34 (20.90) | 46.20 (20.90) | 49.04 (19.88) |
| Real, 1 client, ms/step (tokens/step) | 19.05 (2.78) | 18.01 (2.44) | 18.04 (2.46) | 19.01 (2.78) |
| Real, 4 clients, ms/step (tokens/step) | 30.20 (9.94) | 29.17 (10.45) | 29.18 (10.45) | 30.50 (9.66) |
| Real, 8 clients, ms/step (tokens/step) | 48.67 (20.90) | 41.30 (19.14) | 41.01 (18.96) | 47.22 (19.88) |
| Cold 24,338-token request (s) | 6.618 | 6.403 | 6.404 | 6.647 |
| First image token (s) | 0.502 | 0.517 | 0.548 | 0.508 |
| KV pool tokens | 656,400 | 941,800 | 941,800 | 656,400 |
| Expert RAM bytes | 0 | 0 | 0 | 0 |
| Actual helper experts | 8,986/9,049/1,353 | 9,722/9,722/1,548 | 9,722/9,722/1,548 | 8,986/9,049/1,353 |

The real eight-client step fell from 47.22–48.67 ms to 41.01–41.30 ms. B held 941,800 KV tokens and all expert weights stayed on cards. The R9700 held 4,086 experts in each B start. This result is for the production layout. The separate stated-cache E arm exposed the remaining spare-slot accounting issue.

Raw timed output is in `artifacts/RSC72/production-abba.log`.

## Full-cache expert reservation

The repaired arm E reached 1,048,588 cache tokens. It held 3,488 of 3,520 engine experts, with 81,100,800 bytes of expert weights in RAM and spare capacity on the tail card. The remeasure's gross plane included the mover's spare. During startup, the mover can also borrow unused KV and activation arena memory, so live occupancy alone cannot verify that the experts fit when those pools are in use.

The remeasure's expert plane already deducts both full pools. The follow-up deducts the mover's spare before dividing by the expert unit. It retries at most once and warns for each rank with a shortfall after the final remeasure.

| Replayed layout | Expert plane (bytes) | Gross slots | Slots after spare | Normal engine experts | Helper experts |
| --- | ---: | ---: | ---: | ---: | --- |
| Production automatic cache | 10,447,418,872 | 4,120 | 4,086 | 4,086 | 9,722 / 9,722 / 1,548 |
| Arm E stated cache | 8,925,935,096 | 3,520 | 3,486 | 3,486 | 9,722 / 9,722 / 2,148 |

Both replays use the recorded planes, a 2,535,424-byte expert unit and the mover's per-stride spare formula. Replaying ownership with the real model file, heat file and room on each helper assigns all 25,078 normal experts exactly once in each layout. The result above is a card-free replay. The fresh-start gate separately checks the live counts, cache totals and known answer.
