# Flash-Next live-policy calibration: 2026-11-10 values against 2026-11-19 values

Flash-Next 4-GPU, parity-long3, stock power, one launch per arm. Cold time to first token of a 27K prompt, four fills in order.

| run | release | values | cold 27K TTFT, fills 1-4 (s) | outcome |
|---|---|---|---|---|
| A1 | 2090.19.3 | 2026-11-10 | 8.31, 7.87, 7.85, 7.53 | completed |
| B1 | 2090.19.3 | 2026-11-19 | 8.91, 8.86, 9.02, 8.96 | completed |
| B2 | 2090.19.3 | 2026-11-19 | 11.24, 11.09 | server stopped by the heat guard (fixed since) |
| A2 | 2090.19.3 | 2026-11-10 | 8.15, 7.98, 8.00, 7.47 | crashed in the long-context test (combine race, fix since) |
| A3 | 2090.22.0 | 2026-11-10 | 8.23, 7.86, 7.83, 7.57 | all tests completed |

A3 also: 1-stream decode 24.3 ms a step, document prefill 3,695 tok/s, both long-context tests completed, 9 expert moves
committed. Its run record was not published because the parity script still expected the removed calibration key.

The shared store now holds the 2026-11-10 values; the 2026-11-19 row is kept in a backup beside it. Only one clean run of the
2026-11-19 values (B1) is comparable.
