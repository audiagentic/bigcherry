# Supplemental ENG18 draft-shortening ABBA

Each of A1 (depth 3), B1 and B2 (depth 7 with the existing four-row short block from two decoding streams), and A2 (depth 3) ran in an independent short queued GPU lease against the same installed read-only release. Two repetitions per launch with identical four-class prompt variants and seeds across settings, greedy decoding, 160 requested output tokens/stream. The engine's exact decode-time denominator is used; this table does not use client wall-time throughput.

| Decoding streams | A median tok/s | B median tok/s | B vs A | A accepted/step | B accepted/step | A ms/step | B ms/step | A identical-launch token ID parity | B identical-launch parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 2 | 298.28 | 301.63 | +1.12% | 4.457 | 4.593 | 20.994 | 21.416 | 3/4 | 4/4 |
| 4 | 420.42 | 423.31 | +0.69% | 6.989 | 7.161 | 24.572 | 24.895 | 8/8 | 8/8 |
| 8 | 564.51 | 568.78 | +0.76% | 12.463 | 12.823 | 32.490 | 33.118 | 14/16 | 15/16 |

**Verdict:** The 4–7% eight-stream throughput loss observed in Stage 1 did not reproduce on this matched ABBA. At 2/4/8 streams B is only 0.7–1.1% faster by median; B's slightly longer step was compensated by more accepted candidates per step. Identical depth-3 eight-stream launches themselves had only 14/16 matching output-token hashes, proving that minor concurrent batching/tie-order drift exists without any change of spec setting. No setting promotion: differences are smaller than the observed acceptance/workload variation, and concurrent strict output parity is not established.

The compact raw acceptance/proposal counts, decode steps, timings and per-request output-token SHA-256 are in [draft_abba_summary.json](draft_abba_summary.json). This is a focused screen, not a full production load soak. The Stage 1 depth-7 long-prompt one-stream advantage remains a trade-off rather than an overall no-regression decision.
