# Qwen3.8-27B

## Radiance v2.4.1 benchmark

[REL02](../../../../evidence/2026-11-30-rel02-2.4.1-regression/README.md)
measured candidate `0a4b114e9` on two RX 7900 XTX cards and an R9700.
These are means for `qwen27b-tp3-long-q8`.

| Metric | Measured |
| --- | ---: |
| Document prefill (44K) | 2,286 tok/s |
| Single-stream output | 121.8 tok/s |
| Six-stream aggregate output | 290.1 tok/s |
| Cold time to first token (27K) | 11.215 s |

The six-stream rate divides total output tokens by elapsed time across the
six requests. The speed runs used the former efficient profile (R9700 at
−100 mV), with the host KV tier off. The [power evidence](../../../../evidence/2026-12-02-rsc30-reply-stability/README.md)
records reply deviations at that offset. The shipped efficient profile
no longer undervolts the R9700; these rates are not results for that setup.

The separate `qwen27b-tp3-q8` quality run (no speculation, 8,240 scored
positions) recorded **0.000836 mean KLD** and **97.852% top-1 agreement**
against the stored BF16 reference.
