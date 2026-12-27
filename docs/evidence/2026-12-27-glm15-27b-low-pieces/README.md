# Two exchange pieces for the 27B on three cards (GLM15)

`qwen27b-tp3-long-q8` with `ts_pieces_low=2,ts_pieces_low_min=49152` added to its all-reduce pin (B) against the layout as it was (A). One build with #3887, order A B B A, 27 December 2026. Cards: two RX 7900 XTX and one R9700. The draft window was fixed at 7 tokens in both arms so that the steps are equal; the layout itself adapts it.

| Clients | Drafted tokens a step | A, ms a step | B, ms a step | A, tok/s | B, tok/s |
|---:|---:|---|---|---:|---:|
| 1 | 7.0 | 21.28, 21.31 | 21.30, 21.33 | 179 | 179 |
| 2 | 6.1 | 21.17, 21.21 | 21.21, 21.20 | 222 | 222 |
| 4 | 11.8 | 25.71, 25.69 | 24.77, 24.75 | 331 | 339 |
| 8 | 23.2 | 37.00, 36.94 | 33.12, 33.08 | 415 | 448 |

- Known answers right in every arm (8 of 8, twice), no fault.
- A cold prompt of 38,900 tokens took 16.43 to 16.67 s in both arms.
- The start log showed the setting: B "below it 2 from 49152, else 1", A "below it 1".
- Without the lower limit two pieces cost time at one and two clients, whose steps are mostly 8 rows (40,960 elements). The limit keeps those in one piece.
- The exchange gives the same bytes in both forms (bench of the same day, 0 mismatches).

Not measured: the adaptive draft window, where steps can be smaller and the gain with them.
