# Qwen3.8-27B TP3 baseline on bc-radiance 2030.7.0 / 2030.8.0

2026-11-29, 05:15 to 05:57 AEDT (exact UTC times per arm in `summary.json`). XTX, XTX, R9700 (TP3),
`long` configs (262,144 tokens a session, 8 sessions, draft depth 3), stock power, unprofiled, one gpu lease an arm.
Each config was started from a `--native-config` copy of its release config with only the port and the power profile
changed.

The q8 and q6bc full arms ran on 2030.7.0. 2030.8.0 was then installed, which stops the older release from starting, and
the other six arms ran on it. `bin/radiance` and every file of the two installs outside `bc-serve`, `bc-release`, the
release metadata and the added q4bc config are byte-identical; the other three configs are unchanged.

| Name | Model |
|---|---|
| q8 | upstream IQ8R, plain head |
| q6bc | our IQR-V4 6-bit with our three-rank vocabulary head |
| q6 | upstream IQ6R-L V4, plain head |
| q4bc | upstream IQ4R-L V4 trunk, our three-rank vocabulary head, 6-bit token table |

The speed runs did not measure output quality; it was scored the same day (Quality, below).

## Quality against bf16

2030.8.0, each release `long` config with its exact wire, no speculation, stock power, scored with `bc-serve quality`
against a stored bf16-weights reference (rad-kld-corpus-4, 8,240 positions).

| Model | Mean KLD | Median | p99 | p99.9 | Top-1 | Perplexity ratio |
|---|---|---|---|---|---|---|
| q8 | 0.001454 | 0.000525 | 0.0126 | 0.043 | 97.33% | 1.0008 |
| q6 | 0.001674 | 0.000599 | 0.0139 | 0.044 | 97.22% | 1.0010 |
| q6bc | 0.001923 | 0.000689 | 0.0153 | 0.064 | 96.81% | 1.0018 |
| q4bc | 0.008575 | 0.003133 | 0.0850 | 0.183 | 94.55% | 1.0055 |

- The same method on 2020.8.7 with the short TP3 config gave q8 0.001511 (p99 0.0126, top-1 97.27%) and q6bc 0.001906
  (p99 0.0164, top-1 96.82%). Today's q8 and q6bc are the reference points for this table.
- q6 (upstream IQ6R-L) is 15% above q8 in mean KLD and 13% below q6bc, with top-1 0.1 points under q8.
- q4bc has 5.9 times q8's mean KLD and top-1 2.8 points under it. Upstream publishes 0.00297 for its IQ4R-L-V4 against
  0.00046 for IQ8R-V4 (6.5 times), on its own corpus and one card, so only the ratios can be set side by side. That is
  in line, and does not isolate what our three-rank head and 6-bit token table change: upstream's own head was not
  scored on this corpus.

## Capacity

All four served a 255,743-token prompt and 256 generated tokens in one session.

| Config | Pool tokens a rank (own split) | Common split |
|---|---|---|
| q8 | 1,442,463 | 752,159 |
| q6bc | 1,520,927 | 863,775 |
| q6 | 1,495,199 | 830,111 |
| q4bc | 1,602,271 | 980,639 |

## Decode: ms a step (aggregate tokens/s)

512-token prompts, 256 tokens, seeds 7, 21 and 42. An arm value is the median over seeds; each cell is the mean of two
arms, run in mirrored order. The two arms of a config differ by at most 1.1% in ms a step. Aggregate tokens/s also moves
with draft acceptance, which varies between runs above one stream (q8 at four streams: 317 and 330), so ms a step is
the steadier figure.

| Streams | q8 | q6bc | q6 | q4bc |
|---|---|---|---|---|
| 1 | 20.39 (123.7) | 22.12 (112.9) | 22.64 (116.3) | 21.68 (115.1) |
| 2 | 21.66 (217.4) | 23.41 (189.8) | 24.37 (194.5) | 23.35 (191.2) |
| 4 | 25.70 (323.5) | 26.41 (289.2) | 26.89 (314.0) | 25.45 (304.9) |
| 8 | 36.63 (410.4) | 37.95 (369.5) | 40.08 (384.9) | 39.02 (368.5) |

## Prefill, one stream: first-token time (prompt tokens/s)

Median of three seeds, one arm a config.

| Prompt tokens | q8 | q6bc | q6 | q4bc |
|---|---|---|---|---|
| 516 | 253 ms (2,041) | 280 ms (1,844) | 272 ms (1,896) | 276 ms (1,873) |
| 2,024 | 793 ms (2,552) | 782 ms (2,588) | 784 ms (2,581) | 779 ms (2,598) |
| 8,129 | 3.26 s (2,494) | 3.22 s (2,526) | 3.21 s (2,531) | 3.22 s (2,524) |
| 32,460 | 13.88 s (2,339) | 13.64 s (2,380) | 13.63 s (2,381) | 13.66 s (2,377) |
| 255,743 (one seed) | 175.6 s (1,457) | 172.9 s (1,479) | 173.8 s (1,471) | 173.5 s (1,474) |

At 255,743 tokens, decode took 33.8, 35.7, 36.2 and 35.2 ms a step (2.80, 2.52, 2.80 and 2.63 tokens a step).

## Prefill, concurrent: streams of about 8K tokens, each with its own prompt

Last first-token time (all prompt tokens over that time, tokens/s). Median of three seeds, one arm a config. A stream
that has its first token starts decoding beside the others' prefill.

| Streams | q8 | q6bc | q6 | q4bc |
|---|---|---|---|---|
| 2 | 8.01 s (2,032) | 8.14 s (2,005) | 8.12 s (2,010) | 8.11 s (2,009) |
| 4 | 15.62 s (2,061) | 16.01 s (2,026) | 16.02 s (2,025) | 16.01 s (2,026) |
| 8 | 31.86 s (2,044) | 32.64 s (1,995) | 32.70 s (1,992) | 32.38 s (2,008) |

## Against earlier releases

This is also the serving check of the vocabulary head's padding skip (#1797), which of these four reaches q6bc and q4bc.
Decode is compared with 2030.5.2 (`../2026-11-29-eng09-2.3-baseline`, same workload, mean of two arms):

| Streams | q8, ms a step | change | q6bc, ms a step | change |
|---|---|---|---|---|
| 1 | 20.39 to 20.39 | 0.0% | 22.22 to 22.12 | -0.4% |
| 2 | 21.61 to 21.66 | +0.2% | 23.34 to 23.41 | +0.3% |
| 4 | 25.43 to 25.70 | +1.1% | 26.34 to 26.41 | +0.2% |
| 8 | 36.28 to 36.63 | +1.0% | 37.91 to 37.95 | +0.1% |

- No decode regression in q6bc. The head's single-card saving on the slowest rank (about 0.12 to 0.14 ms) is under 1% of
  a step; a comparison across releases, which differ in more than this change, cannot isolate it. q6bc against q8 narrowed
  by 0.1 ms at one stream and 0.3 ms at eight, which does not prove it.
- At one stream, draft acceptance at temperature 0 equals a 2030.5.2 arm on every seed, for q8 and for q6bc (the two
  2030.5.2 q6bc arms themselves read 0.6007 and 0.6000 on one seed). The 255,743-token session's acceptance equals
  2030.5.0's for both. This is consistent with unchanged tokens but is not a comparison of the output text. Above one
  stream, acceptance differs between two runs of one release and shows nothing.

## First-token time: same-day pairs

The prefill table above reads above 2030.5.0's earlier numbers (`../2026-11-29-eng09-2.3-baseline`; 2K to 32K prompts: q8
0.2 to 2.6%, q6bc 2.1 to 3.6%). Same-day mirrored pairs (old, new, new, old; five seeds at about 2K, 8K and 32K tokens,
one stream) show no release behind it:

| Mean over seeds of newer/older - 1 | q8 2K / 8K / 32K | q6bc 2K / 8K / 32K |
|---|---|---|
| 2030.8.0 against 2030.5.2 | +0.3 / +0.1 / +0.1% | -0.2 / -0.5 / +0.1% |
| 2030.5.2 against 2030.5.0 | -0.4 / -0.4 / +0.1% | +0.1 / +0.1 / +0.1% |

- Single launches are noisy: one seed repeated on one release differs by up to 6.7% at 2K, 2.9% at 8K and 3.1% at 32K.
  The medians of an arm's five seeds differ between its release's two arms by at most 1.5% at 2K and 0.8% at 8K and 32K.
- 2030.5.0 itself now reads like the newer releases: at 32K its q8 arm medians are 13.89 and 13.85 s and its q6bc
  medians 13.69 and 13.72 s, where its earlier session read 13.73 and 13.36 s (three seeds there, five here). The gap
  came with that session, not with a release. What differed then was not identified.
- So compare first-token times across releases with same-day pairs, not with a stored session.

Per-arm values and per-seed figures are in `summary.json`. Raw run folders were not kept.
