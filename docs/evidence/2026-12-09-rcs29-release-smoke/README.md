# RCS29: qwen27b-tp3-q8 smoke of the released bundle without libr3 (2026-12-09)

`bc-radiance-2060.8.0` (libr3d-bc, no libr3 in the bundle) against `bc-radiance-2060.3.2` (libr3), each served from its own installed release with its own
`qwen27b-tp3-q8` configuration at stock power, three gfx1100 cards, one GPU lease for both, the same fixed greedy prompts. One run per release.

**Result: PASS.** All eleven greedy outputs are identical between the two releases.

| outputs | text hashes (equal in both releases) |
|---|---|
| short 1..5 | `df7fd4411991364f` `7d913efea948673e` `c87cbcd18e929a0e` `fff22ac310889ad6` `46455dcea74d04e3` |
| image | `23f813f018850293` |
| long prefill 1..3 | `035583a51ef37738` `69cf724eb60ea67c` `69cb991e0a4494c6` |
| 600-token decode 1..2 | `2ac96fa82dd0193d` `bdf31774d097bf15` |

| measure | 2060.3.2 | 2060.8.0 |
|---|---|---|
| decode, ms per token (two 600-token runs) | 8.558 / 7.935 | 8.556 / 7.943 |
| long-prefill time to first token, ms | 2212.5 / 2225.2 / 2307.8 | 2224.8 / 2216.9 / 2295.5 |
| 8 streams, tokens per second | 702.63 | 723.96 |
| start to running, s | 28 | 31 |

Both stopped cleanly. The processes of the 2060.8.0 run mapped `libr3d-bc.so` and no `libr3.so`; the 2060.3.2 run mapped `libr3.so`.

## Accepted gaps

- No KL measurement: the acceptance is greedy text identity and speed.
- One run per release here; the repeated A/B runs are in [the S13 rehearsal](../2026-12-09-rcs29-s13-rehearsal/README.md).
- Rows no shipped configuration selected were dropped. They come back from the tag `rcs29-libr3-restore`
  ([row record](../../design/radiance-libr3-row-disposition.md)).
