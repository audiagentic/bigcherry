# ENG18: why 7 drafts do not pay at eight streams on the 27B TP3 layout

Installed bc-radiance 2060.8.2, `qwen27b-tp3-long-q8`, per-op profile on, 8 short prompts decoding together, one run an
arm. "Wide layer trial": a scratch libr3d-bc build that sends the gfx1100 IQ8R multiply to the tiled row above 32 rows
when N >= 12288 (not shipped). Profile tables are running totals: only the last one of each rank is used.

| ms per decode step | 3 drafts | 7 drafts | 7, wide layer trial |
|---|---|---|---|
| step (wall) | 46.9 | 84.5 | 75.3 |
| gfx1100: wide layer (ffn_gate_up) | 6.1 | 28.8 | 16.8 |
| gfx1100: other multiplies | 9.0 | 16.7 | 17.7 |
| gfx1100: drafter and the rest | 15.1 | 16.4 | 17.0 |
| gfx1100: exchange and wait | 15.0 | 23.9 | 25.0 |
| gfx1201: all but exchange | 24.9 | 27.2 | 28.7 |
| gfx1201: exchange and wait | 20.1 | 58.8 | 47.7 |
| accepted drafts per step, 8 streams | 13.5 | 19.3 | 20.8 |

Tokens a step are 8 plus the accepted drafts: 21.5 against 27.3 to 28.8. To match 3 drafts, a 7-draft step has to take
at most 60 to 63 ms.

Estimates, not measured, from the trial's figures:
- Rebalancing the shards so that the gfx1201 and the gfx1100 cards finish together: about 68 ms.
- gfx1100 multiplies that grow no faster than the rows (twice the 3-draft time): about 72 ms.
- Both together: about 64 ms, still no better than 3 drafts.

Verdict: leave 3 drafts from two streams (`draft-short-from: 2`). Doubling the verified rows costs more in compute and
host-memory exchange than the extra accepted tokens return. A workload with much higher acceptance past the third
draft would change this; the break-even moves with it.
