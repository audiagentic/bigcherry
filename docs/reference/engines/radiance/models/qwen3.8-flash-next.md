# Qwen3.8-Flash-Next

## Radiance v2.4.1 benchmark

[REL02](../../../../evidence/2026-11-30-rel02-2.4.1-regression/README.md)
measured candidate `0a4b114e9` in three accepted launches of
`flashnext-4gpu`: an R9700 engine GPU, two RX 7900 XTX helpers and an RX
6900 XT tail, at stock power with live placement off.

| Metric | Measured |
| --- | ---: |
| Document prefill | 3,707 tok/s |
| Long-7 prefill | 2,424 tok/s |
| Long-8 prefill | 2,481 tok/s |
| Single-stream decode step | 24.58 ms |
| Six-stream decode step | 48.88 ms |
| Cold time to first token | 10.06 s |

Prefill rates describe engine-side prompt processing. Decode step times
are latency, not client-output tok/s. The results apply to the measured
candidate and layout.
