# VTP51: a cache-derived limit for the GDN out-projection prefetch is rejected

Question: the delta-net out-projection weight prefetch (8 MiB) is issued only on steps of at most four sequences, a
hand-picked number. Does `floor((on-die cache - 8 MiB) / (2 x per-rank recurrent state bytes a sequence))`
(rad0075, `rad0075-patch.py.txt`) serve at least as well?

**No: with it, 6-stream decode is slower, and two 6-stream outputs differ. rad0075 is not taken.**

## The cache query

HSA reports the shared L3 on these cards: 96 MiB (gfx1100), 64 MiB (gfx1201), 128 MiB (gfx1030), as the kernel topology
does. ROCr returns `HSA_CACHE_INFO_SIZE` in **KiB** (a probe running the patch's own query gave 98304 for gfx1100).
The patch as first written read it as bytes, so its "96 KiB" cache was below the 8 MiB read, the limit was 0 and the
prefetch was never issued: at one stream with `profile-ops` the control issued 23,616 out-projection prefetches and the
candidate none, and one stream read +0.2 ms a step (20.49 and 20.50 against 20.28 and 20.32). The builder note that
prints the limit does not reach the engine log. With the unit corrected the candidate issued 23,616, as the control.
Nominal corrected limits on this layout are 24 to 58 sequences, so with at most 8 sessions the prefetch is always on.

## Method

Two managed lane builds of one tree on the 2.3.0 pin, without and with the corrected rad0075. `qwen27b-tp3-q8` of
release 2030.11.1 (bf16_i8), `stock` power, each build's own engine through `--engine-binary`. One start and one gpu
lease an arm, order A B B A, 29 November 2026, 14:49 to 15:11 AEDT (unit-bug arms: from 14:36). An arm runs 1, 4, 6 and
8 streams, three seeds, three repetitions (nine rounds a level; 512-token prompts, 192 new tokens, temperature 0), then
a fixed-prompt text pass (128 tokens, `ignore_eos`). Run once with the shipped draft depth 3 and once with
`num-speculative-tokens: 0`, where every decode step has one row a sequence. All rounds completed.

## Result: drafting off (the clean cell)

Median decode ms/step, arms A1, A2 (control) and B1, B2 (rad0075):

| Streams | control | rad0075 |
|---:|---|---|
| 1 | 15.600, 15.593 | 15.574, 15.607 |
| 4 | 17.536, 17.540 | 17.533, 17.548 |
| **6** | **19.181, 19.182** | **19.295, 19.302 (+0.12 ms, +0.6%)** |
| 8 | 19.269, 19.244 | 19.236, 19.263 |

At six streams every candidate round of B1 (19.287 to 19.305) is above every control round of A1 (19.171 to 19.196);
`summary.json` has each arm's range.

Text: the two control arms agree on every prompt. At six streams, prompts 0 and 1 came out the same in both candidate
arms and different from both control arms. At four streams one prompt differed in one candidate arm only. At 1 and 8
all arms agree. The prefetch only reads, so the cause of the six-stream difference is unexplained; it was not examined.

## Result: draft depth 3

| Streams | control | rad0075 |
|---:|---|---|
| 1 | 20.267, 20.292 | 20.314, 20.314 |
| 4 | 25.845, 25.893 | 25.818, 25.717 |
| 6 | 32.185, 32.200 | 32.389, 32.264 |
| 8 | 36.818, 36.605 | 37.385, 36.896 |

Six and eight streams lean slower, but accepted tokens a step vary between arms (23.2 to 24.1 at eight), so these cells
alone would not decide. Concurrent outputs differ between starts of the control too at this depth.

## What follows

- The four-sequence limit stays. It is still a literal. A cache-capacity quotient does not predict where the read stops
  paying: it admits 24 or more sequences, while six already costs time. Why eight is level when six is slower was not
  examined.
- The 8 MiB read size: only 8 MiB was run, so these data do not say how to derive it.
- Flash-Next TP2 was not run: one slowdown rejects the formula. Its path also issues the read only on steps of at most
  16 rows (27B: 32), so at depth 3 most steps of five or more sequences would not reach the sequence limit.
