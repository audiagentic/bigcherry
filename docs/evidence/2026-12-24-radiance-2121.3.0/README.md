# Radiance 2121.3.0 release measurements

Gate E passed on 24 December 2026 on the published [2121.3.0 bundle](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`), ROCm 7.2.4, build `07d8de91407ce39af31d8807bc8d5efc`, payload digest prefix `dfefc8807f391b3a`. The archive checksum and installation verification passed. Archive SHA-256: `43a5acce9fab5bad8051d4f8ea8caca7c294195418b635cadb3fbad31e077166`.

## Workload and layout

Stock power; shipped presets. XTX means Radeon RX 7900 XTX; R9700 means Radeon AI PRO R9700; 6900 XT means Radeon RX 6900 XT. See [model configurations](../../reference/engines/radiance/models/README.md) for configured context and shared cache limits. Actual peak context occupancy was not captured.

| Preset | Precision, topology and cache |
| --- | --- |
| qwen27b-tp3-q8 | Qwen3.8-27B IQ8R; TP3 (2 XTX + R9700); BF16 K / INT8 V |
| flashnext-4gpu | Flash-Next FP8 / IQ4R; R9700 + 2 XTX + 6900 XT helpers; INT8 KV |
| qwen4-tp2-xtx-iq8r | Qwen4-35B-A3B IQ8R; TP2 (2 XTX); INT8 KV |
| glimmer15-tp2-xtx-iq8r | Muse Glimmer IQ8R; TP2 (2 XTX); BF16 K / INT8 V |
| glimmer15-tp3-iq8r | Muse Glimmer IQ8R; TP3 (2 XTX + R9700); INT8 KV |
| nemochonk-tp3-xtx | NemoChonk IQ8R trunk / INT8 head / MXFP4 experts; TP3 (2 XTX + R9700); BF16 KV |

The [gate script](../../../tools/lab/radiance/gate-e.sh) measures completion tokens over elapsed wall time for a five-token prompt and 128 output tokens (temperature zero), then prompt tokens over elapsed wall time for approximately 1,000 input tokens and one output token. The [load script](../../../tools/lab/radiance/gate_e_load.py) warms up with a 32-token request, then runs four sequential requests and eight submitted together, each with 256 output tokens, temperature zero and EOS ignored. Easy prompts are repetitive number facts; real prompts are varied chat tasks including code, reasoning and translation. The mixed test starts up to four 512-token chat replies, then a long prompt (eight real tasks repeated twelve times) with 16 output tokens. Exact token counts for the long prompt and individual cache hits were not retained.

## Client throughput

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-q8 | 220.1 | 2613 | 159.7 | 533.5 | 66.7 |
| flashnext-4gpu | 149.9 | 3911 | 136.4 | 203.0 | 25.4 |
| qwen4-tp2-xtx-iq8r | 291.9 | 5802 | 227.9 | 560.2 | 70.0 |
| glimmer15-tp2-xtx-iq8r | 271.6 | 2737 | 120.2 | 385.0 | 48.1 |
| glimmer15-tp3-iq8r | 287.0 | 2279 | 130.6 | 297.4 | 37.2 |
| nemochonk-tp3-xtx | 197.9 | 3586 | 196.2 | 424.7 | 53.1 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples.

| Preset | Easy 1 t/s | Easy 8 aggregate t/s | Easy 8 per submitted request t/s* |
| --- | ---: | ---: | ---: |
| qwen27b-tp3-q8 | 250.2 | 714.1 | 89.3 |
| flashnext-4gpu | 156.3 | 354.1 | 44.3 |
| qwen4-tp2-xtx-iq8r | 321.5 | 818.6 | 102.3 |
| glimmer15-tp2-xtx-iq8r | 261.6 | 746.0 | 93.3 |
| glimmer15-tp3-iq8r | 284.3 | 637.2 | 79.7 |
| nemochonk-tp3-xtx | 330.9 | 790.0 | 98.8 |

## Engine step counters

Measured mean decode-step durations and client completion tokens divided by engine step count, not directly measured engine token throughput or MTP acceptance. No engine-only token rate is claimed.

| Preset | Real 1 ms/step | Real 1 tokens/step | Real 8 ms/step | Real 8 tokens/step | Easy 1 ms/step | Easy 1 tokens/step | Easy 8 ms/step | Easy 8 tokens/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-q8 | 21.20 | 3.61 | 35.32 | 20.90 | 21.19 | 5.45 | 34.88 | 25.92 |
| flashnext-4gpu | 19.20 | 2.74 | 90.22 | 18.96 | 19.51 | 3.15 | 69.34 | 25.28 |
| qwen4-tp2-xtx-iq8r | 10.47 | 2.50 | 16.34 | 10.04 | 10.52 | 3.47 | 16.01 | 14.03 |
| glimmer15-tp2-xtx-iq8r | 26.66 | 3.44 | 47.40 | 22.26 | 26.23 | 7.06 | 46.17 | 35.93 |
| glimmer15-tp3-iq8r | 24.22 | 3.47 | 63.29 | 22.26 | 24.05 | 7.06 | 53.75 | 35.93 |
| nemochonk-tp3-xtx | 11.07 | 2.28 | 17.80 | 8.33 | 11.39 | 3.86 | 18.38 | 15.52 |

## Mixed-load latency and repeatability

| Preset | Long-prompt TTFT (s) | Longest reply pause (s) | Intersecting gap p95 (ms) | Worst intersecting gap (ms) | Mean short-reply completion (s) | Exact text repeat | Startup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| qwen27b-tp3-q8 | 2.61 | 1.40 | 1398.46 | 1398.50 | 7.36 | 4/4 | 25 |
| flashnext-4gpu | 2.05 | 0.53 | 533.61 | 533.74 | 12.58 | 4/4 | 112 |
| qwen4-tp2-xtx-iq8r | 1.52 | 0.36 | 357.75 | 357.97 | 4.54 | 4/4 | 24 |
| glimmer15-tp2-xtx-iq8r | 6.71 | 1.16 | 66.77 | 1162.62 | 9.71 | 4/4 | 19 |
| glimmer15-tp3-iq8r | 7.50 | 1.25 | 87.40 | 1250.34 | 11.19 | 4/4 | 46 |
| nemochonk-tp3-xtx | 3.15 | 0.58 | 34.07 | 577.57 | 5.76 | 3/4 adaptive; 4/4 fixed | 33 |

All requests completed. Three short replies were active at long-prompt arrival for Qwen4 and NemoChonk; four for the remaining presets. Repeat is exact generated text across four temperature-zero requests, not top-1 agreement against a reference. NemoChonk timing uses the shipped adaptive window; its fixed repeat is separate. No KLD reference or token-level agreement measurement, draft acceptance fraction, individual stream rates or maximum-context multi-session capacity measurement was retained. No stock-engine speedup is inferred.

## Retained result

```text
2121.3.0 | 07d8de91 | 112 s | 25 s | PASS (decode tok/s: flashnext-4gpu 149.9, qwen27b-tp3-q8 220.1; prefill tok/s at about 1k tokens: 3911, 2613; load flashnext-4gpu: easy1_tps=156.3 easy8_tps=354.1 easy1_ms_step=19.51 easy1_tok_step=3.15 easy8_ms_step=69.34 easy8_tok_step=25.28 real1_tps=136.4 real8_tps=203.0 real1_ms_step=19.20 real1_tok_step=2.74 real8_ms_step=90.22 real8_tok_step=18.96 mixed_first_s=2.05 mixed_pause_s=0.53 mixed_active=4/4 mixed_p95_ms=533.61 mixed_worst_ms=533.74 mixed_done_s=12.58 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=250.2 easy8_tps=714.1 easy1_ms_step=21.19 easy1_tok_step=5.45 easy8_ms_step=34.88 easy8_tok_step=25.92 real1_tps=159.7 real8_tps=533.5 real1_ms_step=21.20 real1_tok_step=3.61 real8_ms_step=35.32 real8_tok_step=20.90 mixed_first_s=2.61 mixed_pause_s=1.40 mixed_active=4/4 mixed_p95_ms=1398.46 mixed_worst_ms=1398.50 mixed_done_s=7.36 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 24 s, decode 291.9, prefill 5802, load: easy1_tps=321.5 easy8_tps=818.6 easy1_ms_step=10.52 easy1_tok_step=3.47 easy8_ms_step=16.01 easy8_tok_step=14.03 real1_tps=227.9 real8_tps=560.2 real1_ms_step=10.47 real1_tok_step=2.50 real8_ms_step=16.34 real8_tok_step=10.04 mixed_first_s=1.52 mixed_pause_s=0.36 mixed_active=3/3 mixed_p95_ms=357.75 mixed_worst_ms=357.97 mixed_done_s=4.54 repeat=4/4 failed=0; glimmer15-tp2-xtx-iq8r 19 s, decode 271.6, prefill 2737, load: easy1_tps=261.6 easy8_tps=746.0 easy1_ms_step=26.23 easy1_tok_step=7.06 easy8_ms_step=46.17 easy8_tok_step=35.93 real1_tps=120.2 real8_tps=385.0 real1_ms_step=26.66 real1_tok_step=3.44 real8_ms_step=47.40 real8_tok_step=22.26 mixed_first_s=6.71 mixed_pause_s=1.16 mixed_active=4/4 mixed_p95_ms=66.77 mixed_worst_ms=1162.62 mixed_done_s=9.71 repeat=4/4 failed=0; glimmer15-tp3-iq8r 46 s, decode 287.0, prefill 2279, load: easy1_tps=284.3 easy8_tps=637.2 easy1_ms_step=24.05 easy1_tok_step=7.06 easy8_ms_step=53.75 easy8_tok_step=35.93 real1_tps=130.6 real8_tps=297.4 real1_ms_step=24.22 real1_tok_step=3.47 real8_ms_step=63.29 real8_tok_step=22.26 mixed_first_s=7.50 mixed_pause_s=1.25 mixed_active=4/4 mixed_p95_ms=87.40 mixed_worst_ms=1250.34 mixed_done_s=11.19 repeat=4/4 failed=0; nemochonk-tp3-xtx 33 s, decode 197.9, prefill 3586, load: easy1_tps=330.9 easy8_tps=790.0 easy1_ms_step=11.39 easy1_tok_step=3.86 easy8_ms_step=18.38 easy8_tok_step=15.52 real1_tps=196.2 real8_tps=424.7 real1_ms_step=11.07 real1_tok_step=2.28 real8_ms_step=17.80 real8_tok_step=8.33 mixed_first_s=3.15 mixed_pause_s=0.58 mixed_active=3/3 mixed_p95_ms=34.07 mixed_worst_ms=577.57 mixed_done_s=5.76 adaptive_agreement=3/4 failed=0 repeat=4/4 window=fixed failed=0) payload dfefc8807f391b3a
```
