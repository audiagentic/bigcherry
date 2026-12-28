# Radiance 2130.8.0 partial release measurements

Recorded 28 December 2026 UTC from the completed layout result records of an ongoing Gate E run. This is not a full release pass.

- [Published bundle](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.8.0), release commit `c8b4d733d0187289b3087c51b7e85a35a860493c`, upstream 2.13.0 `fdf733d9307ee462d1ac270973b7b7c18fde8609`, ROCm 7.2.4.
- Build plan `19457b52b351967e971a0abd6a49b420`; archive SHA-256 `5b0d65d9a134ecc2e27ec1d01897115da2de96f5b3b00172196ef07324ba0019` matched the release checksum and receipt. Installed release index identified 2130.8.0.
- Stock power, eight configured sequences. Each completed layout reached running, answered the canary, completed the load test and stopped with exit codes zero. The complete gate result was not available.
- Workload definitions: [Gate E](../2026-11-24-gate-e-runs/README.md). The decode sample is 128 generated tokens from the capital-of-France prompt; prefill uses about 1,000 prompt tokens and one generated token. Realistic and repetitive load tests submit one or eight requests; mixed-load tests use four requests.

| Preset | Model precision | GPU layout | KV cache | Configured cache / session limit |
| --- | --- | --- | --- | --- |
| flashnext-4gpu | FP8 trunk / IQ4R experts | R9700 engine, 2 × RX 7900 XTX and RX 6900 XT helpers | INT8 | 524,288 tokens, YaRN ×2 |
| qwen27b-tp3-long-q8 | IQ8R | 2 × RX 7900 XTX + R9700, TP3 | BF16 keys / INT8 values | automatic sizing, YaRN ×4 |
| qwen4-tp2-xtx-iq8r | IQ8R | 2 × RX 7900 XTX, TP2 | INT8 | 1,048,576 tokens configured |

## Client observations

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 170.0 | 3845 | 139.5 | 248.4 | 160.9 | 341.5 | 2.09 |
| qwen27b-tp3-long-q8 | 194.7 | 2359 | 160.0 | 531.7 | 268.8 | 762.6 | 3.45 |

The eight-request aggregate divided by eight is 31.05 and 66.46 t/s respectively; these are not individually measured stream rates.

## Engine step counters

These are mean milliseconds and output tokens per step as reported by the load tool, not client throughput.

| Preset | Real 1 ms/step | Real 1 tokens/step | Real 8 ms/step | Real 8 tokens/step | Repetitive 1 ms/step | Repetitive 1 tokens/step | Repetitive 8 ms/step | Repetitive 8 tokens/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 19.52 | 2.86 | 72.90 | 18.96 | 19.54 | 3.25 | 70.20 | 24.67 |
| qwen27b-tp3-long-q8 | 21.24 | 3.64 | 30.86 | 18.62 | 21.25 | 5.89 | 31.30 | 25.28 |

Both runs returned four of four repeat checks with no load failures. Real single-request first-token times were 0.10 s and 0.12 s, respectively. The 27B configuration uses seven draft tokens for one decoding sequence and three from two sequences; measured draft acceptance was not retained in these results.

## Excluded observation: Qwen4

Compiler activity was present at startup and during decode (load average 18.17 after decode), so the successful Qwen4 run is not included in the comparison. Retained observations: decode 290.0 t/s, prefill 5279 t/s, realistic single 235.7 t/s, realistic eight-request aggregate 721.6 t/s, repetitive single 330.5 t/s, repetitive eight-request aggregate 988.6 t/s, mixed first token 1.34 s. Realistic step counters: 10.23 ms and 2.53 tokens per step for one request, 24.07 ms and 18.45 tokens per step for eight. A quiet rerun is required.

## Qualification gaps

Glimmer and NemoChonk had no completed result in the captured run. Reference KLD (mean token-distribution KL divergence against a stated reference), top-1 agreement, individual stream rates, measured draft acceptance and maximum-context simultaneous-session qualification are not available for this release. No stock-engine baseline or matched release speedup is claimed.
