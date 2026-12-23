# How large the checkpoint store must be (RSC44 step 2)

A returning conversation of a model with linear state (NemoChonk) resumes only where a snapshot of that state is still held. This is a card-free model of the store, the pages and four requests at a time. No engine code runs, and the mixed traffic is synthetic: no real traffic is recorded. Use it to rank choices, not to predict hit rates.

## It reproduces the served run

NemoChonk on three cards, 48 slots, 12 conversations of 35K tokens, 30 others, then the 12 return. After a restart 8 new conversations return, then the 12. The same commit was built without and with the cost order (rad0135).

| | Shipped order, measured | Model | Cost order, measured | Model |
|---|---:|---:|---:|---:|
| Displaced returns warm, of 12 | 0 | 0 | 0 | 0 |
| New live returns warm, of 8 | 8 | 8 | 8 | 8 |
| Tokens recomputed on the 8 | 4,716 | 1,872 | 23,148 | 10,064 |

The absolute recomputed tokens differ. The direction agrees: the cost order drops the last snapshot of an idle conversation when another lies one interval below. Median return time of the 8 was 1.25 s with the shipped order and 4.9 s with the cost order. Decode was level (190/426/429 against 189/426/427 tokens/s at 1/4/8 clients).

VRAM and the RAM tier together held 2.6 million tokens, and the 42 conversations need 1.5 million. The pages fitted. The slots did not.

## Size matters, the order does not once the size is right

Share of prompt tokens recomputed, in percent. Six seeds, 300 turns (900 at 4K), 2.6 million tokens of pages, median conversation 4K, 15K and 40K. "Rewrite" is the share of turns that change the end of the last message. Slots beyond 48 cost 1/8, 1/4, 1/2 and 1 times the bytes of the cached pages.

| Slots | Order | 4K, 0 / half / all rewrite | 15K | 40K |
|---:|---|---|---|---|
| 48 | shipped | 48.9 / 51.0 / 56.0 | 50.9 / 54.4 / 54.1 | 56.4 / 58.3 / 60.4 |
| 48 | cost | 38.6 / 42.9 / 50.4 | 38.1 / 42.6 / 43.2 | 42.7 / 45.0 / 44.7 |
| 155 | shipped | 31.1 / 34.5 / 41.9 | 30.6 / 35.1 / 36.8 | 34.7 / 37.3 / 36.2 |
| 263 | shipped | 28.0 / 32.1 / 40.4 | 28.0 / 31.8 / 34.0 | 32.4 / 35.3 / 34.6 |
| 479 | shipped | 27.4 / 31.7 / 40.1 | 27.6 / 31.5 / 33.8 | 32.4 / 35.3 / 34.1 |
| 479 | cost | 27.4 / 31.7 / 40.1 | 27.6 / 31.5 / 33.8 | 32.4 / 35.3 / 34.1 |
| 910 | shipped | 27.4 / 31.7 / 40.0 | 27.6 / 31.5 / 33.8 | 32.4 / 35.3 / 34.1 |
| no limit | shipped | 27.4 / 31.7 / 39.9 | 27.6 / 31.5 / 33.8 | 32.4 / 35.2 / 34.1 |

At half the bytes of the pages (479 slots) the shipped order is within 0.1 points of a store without a limit. Doubling it gains nothing.

## When RAM is short

Mean of six mixes, shipped order, VRAM 1.05 million tokens, RAM for tier and extra slots together given in tokens of KV. The best fixed split is the best of 20, 40, 60, 80 and 100 percent for slots. A snapshot of NemoChonk costs as much as 3,043 tokens.

| Snapshot cost | RAM | Tier first | Equal shares | Best fixed split |
|---:|---:|---:|---:|---:|
| 3,043 | 200K | 53.4 | 44.5 | 42.0 |
| 3,043 | 500K | 53.3 | 38.8 | 38.6 |
| 3,043 | 1,000K | 53.3 | 35.4 | 35.3 |
| 3,043 | 2,000K | 32.4 | 32.3 | 31.8 |
| 1,000 | 1,000K | 53.3 | 35.0 | 33.5 |
| 11,000 | 1,000K | 53.3 | 40.9 | 39.7 |
| 11,000 | 2,000K | 41.7 | 35.4 | 35.1 |

With ample RAM (3,500K) and a snapshot worth 11,000 tokens, half the page bytes gives 33.2 and more slots give 31.6. That is the known cost of stopping at half.

## Run

`python3 run.py` (recorded trace and graded distances), `python3 size.py`, `python3 rule.py`. Python 3 only. `run.py` and `size.py` also print two further orders ("thin") that helped at 48 slots and not at 479.
