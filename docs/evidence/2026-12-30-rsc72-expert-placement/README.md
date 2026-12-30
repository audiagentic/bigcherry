# RSC72 production A/B/B/A

Stock power on the production layout, installed 2140.0.0 for A and the repaired planner and helper on the same engine and kernel libraries for B. Each arm started and stopped cleanly.

| Measure | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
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

The repaired arm E reached 1,048,588 cache tokens. It held 3,488 of 3,520 engine experts, with 81,100,800 bytes of expert weights in RAM and spare capacity on the tail card. The engine's gross expert plane already deducts the full KV and activation pools. It includes the mover's reserve.

The first candidate reduced the reservation to 3,486. Its sealed-plan restart answered 42, but only 3,454 experts stayed on the engine card. The weights pool shrank with the payload, leaving the same 81,100,800 bytes in RAM and 83.40 MiB of uncommitted VRAM.

The revised candidate uses the existing spare-space rule for exact helper ownership on one discrete engine rank with stated KV. It caps the reported payload capacity beside the mover's reserve on the first measure and funds the full weights pool when it fits in the available room. The KV pool stays fixed. The existing Nano rule and automatic-cache helper path keep their behavior.

| Replayed layout | Expert plane (bytes) | Gross slots | Normal engine experts | Helper experts |
| --- | ---: | ---: | ---: | --- |
| Production automatic cache | 10,361,435,640 on first measure | 4,086 | 4,086 | 9,722 / 9,722 / 1,548 |
| Arm E stated cache | 8,925,935,096 on first measure | 3,520 | 3,486 | 9,722 / 9,722 / 2,148 |

The replays use recorded rank measurements and a 2,535,424-byte expert unit. E charges the recorded 86,208,512-byte mover reserve. Production uses its ordinary measured reservation of 4,086. The real model and heat file assign all 25,078 normal experts exactly once in each layout. Full-cache start receipts are stored in `artifacts/RSC72/full-cache-spare`.

**Fresh stated-cache start.** The first rank measurement admitted 3,486 engine experts. The engine funded its mover by expanding the weights pool from 13,961 to 14,043 MiB beside the same stated cache, for 3,518 mover slots including 32 shadow slots. It held 3,486 of 3,486 experts, and the helpers held their planned 9,722 / 9,722 / 2,148. The pool held 1,048,588 KV tokens and no expert weights were in RAM. The built-in canary passed, the separate known answer was 42 and the server stopped cleanly.

**Fresh automatic-cache production start.** The first measure reserved 4,086 engine experts. The engine held all 4,086 and the helpers held their planned 9,722 / 9,722 / 1,548. The cache held 941,800 KV tokens. It needed no mover top-up and no expert weights were in RAM. Both canaries passed, with a separate known answer of 42 and a clean stop.

## Card-free placement table

The new `bc-serve explain --work-root` used copies of the real production
and stated-cache work roots from step 0c and the same native YAML as each
start. The comparison used the owner map, startup helper counts and the
engine's resident expert count from each saved start. The inspection
did not start a server or measure cards.

| Card role | Production explain | Production held | Stated-cache explain | Stated-cache held |
| --- | ---: | ---: | ---: | ---: |
| Engine | 4,086 | 4,086 | 3,486 | 3,486 |
| First head | 9,722 | 9,722 | 9,722 | 9,722 |
| Second head | 9,722 | 9,722 | 9,722 | 9,722 |
| Tail | 1,548 | 1,548 | 2,148 | 2,148 |
| RAM | 0 | 0 | 0 | 0 |
| **Total** | **25,078** | **25,078** | **25,078** | **25,078** |

The engine rows showed 9.65 GiB in production and 8.23 GiB with the
stated cache. Each head showed 22.95 GiB. The tail showed 3.65 and 5.07
GiB, respectively. The running resident counts match the stored
reservations in both cases. The heat file supplies a hot-first ranking,
so traffic shares are blank.

Offline inspection without a stored plan passed for all five production
layouts and `flashnext-4gpu-1m-cache`. Helper layouts showed a first-start
estimate and an unknown RAM count. Engine-only layouts reported that
they have no helpers. The raw inspect tables and recorded counts are
under `artifacts/RSC72/placement-table`.
