# Glimmer on three GPUs with measured exchange sizes

The private split improved generation throughput by 11.7% at four sessions. Cold prefill still slowed at four sessions. Keep the shipped settings while [GLM14](../../planning/completed/run-glimmer-tp3/GLM14.md) investigates output repeatability and resumed latency.

## Comparison

Two XTX cards and one R9700 exchanged BF16 data through host memory. The control used the [three-card settings](../2026-12-22-glimmer-tp3-exchange/README.md) with the usual size threshold. The trial used two pieces instead of one at 53,248 and 212,992 elements and two instead of eight at 425,984 elements. The trial chose counts using slowest-rank timings with held-out verification. Those counts apply only to this hardware trial.

We ran control A1, trials B1 and B2, then control A2. A reboot interrupted A2 after eight of twelve measurements. The tables use a full replacement A2 after the reboot. All four launches used the same prompts at four, one, then eight concurrent sessions. Each session requested 512 greedy tokens about a trip to Scotland. Throughput counts all generated tokens over wall time from the first request to the final response.

| Sessions | A1 tok/s | B1 tok/s | B2 tok/s | A2 tok/s | Mean change | p95 text gap, control → trial (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 95.89 | 99.79 | 99.72 | 95.96 | +3.99% | 24.45 → 23.55 |
| 4 | 209.23 | 233.62 | 233.62 | 209.02 | +11.71% | 43.48 → 38.94 |
| 8 | 263.66 | 288.67 | 287.94 | 263.68 | +9.34% | 67.57 → 61.83 |

## Cold and resumed requests

Cold requests used 4,188 tokens each with no cache hits and requested one output token. Cold throughput divides the total input tokens by elapsed time through the final response. Resumed requests extended the same inputs and reused 4,096 tokens each. The table averages the slowest first-token time from each launch.

| Sessions | Cold control tok/s | Cold trial tok/s | Resumed control (ms) | Resumed trial (ms) |
|---:|---:|---:|---:|---:|
| 1 | 2329 | 2313 | 272 | 271 |
| 4 | 1992 | 1993 | 810 | 820 |
| 8 | 2280 | 2298 | 1525 | 1523 |

Reversing the order to eight, one, four on the same boot as A1 gave 2,261, 2,316 and 1,966 cold tok/s respectively. Four sessions lost 15.1% relative to one even when run last. First use alone cannot explain the dip.

## What still needs verification

Across the travel, integer sequence, cold and resumed requests, 49 of 52 client positions had identical output hashes across all launches. The eight identical travel prompts always produced seven copies of one output and one of another. The client receiving the unique output changed even between controls.

Repeat on one boot with distinct prompts and fixed admission order. Verify exact per-request outputs and repeat the 0.7% single-session cold loss and the 10 ms four-session resumed delay against control variation before changing serving defaults.
