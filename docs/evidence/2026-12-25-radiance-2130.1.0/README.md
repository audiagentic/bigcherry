# Radiance 2130.1.0 release measurements

Published 25 December 2026, bundle [2130.1.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.1.0), archive `d401103f`, payload `31e91fd9841aa3c4`, upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`), ROCm 7.2.4. The retained [Gate E release record](../2026-11-24-gate-e-runs/README.md) reports PASS for all six presets. The release-tag configurations establish the authored cache and draft settings below; actual resolved RAM sizes and measured context lengths under load are not retained in this record.

| Preset | Weights and GPU layout | Authored cache and draft settings |
| --- | --- | --- |
| qwen27b-tp3-long-q8 | IQ8R; 2 XTX + R9700 (TP3) | BF16 K / INT8 V; host KV auto; YaRN ×4; draft 7, 3 from two sequences |
| flashnext-4gpu | FP8 / IQ4R MoE; R9700 + 2 XTX + RX 6900 XT helpers | INT8 KV; 524,288 shared tokens; YaRN ×2; MTP depth 3 |
| qwen4-tp2-xtx-iq8r | IQ8R; 2 XTX (TP2) | INT8 KV; 1,048,576 shared tokens; host KV off; draft depth 3 |
| glimmer15-tp2-xtx-iq8r | IQ8R; 2 XTX (TP2) | BF16 K / INT8 V; host KV auto; draft depth 7 |
| glimmer15-tp3-iq8r | IQ8R; 2 XTX + R9700 (TP3) | INT8 KV; host KV auto; draft depth 7 |
| nemochonk-tp3-xtx | IQ8R trunk / INT8 head / MXFP4 experts; 2 XTX + R9700 (TP3) | BF16 KV; 1,048,576 shared tokens; host KV auto; adaptive MTP up to 3 |

All six release presets configure eight sessions sharing the cache. The 27B long preset is not comparable with the retired short preset. No stock-engine baseline was measured.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 205.6 | 2704 | 152.8 | 498.0 | 62.3 |
| flashnext-4gpu | 167.0 | 3892 | 141.1 | 216.0 | 27.0 |
| qwen4-tp2-xtx-iq8r | 284.6 | 5802 | 228.9 | 688.9 | 86.1 |
| glimmer15-tp2-xtx-iq8r | 267.3 | 2717 | 117.4 | 369.6 | 46.2 |
| glimmer15-tp3-iq8r | 284.1 | 2279 | 127.1 | 325.6 | 40.7 |
| nemochonk-tp3-xtx | 204.3 | 4090 | 195.8 | 644.1 | 80.5 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 257.1 | 700.2 | 3.03 |
| flashnext-4gpu | 161.3 | 349.5 | 2.09 |
| qwen4-tp2-xtx-iq8r | 319.3 | 1034.0 | 1.59 |
| glimmer15-tp2-xtx-iq8r | 261.4 | 737.3 | 6.76 |
| glimmer15-tp3-iq8r | 284.5 | 639.4 | 7.47 |
| nemochonk-tp3-xtx | 330.3 | 1050.6 | 2.87 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

## Engine step counters

| Preset | Repetitive 1 ms/step | Repetitive 1 tokens/step | Repetitive 8 ms/step | Repetitive 8 tokens/step | Real 1 ms/step | Real 1 tokens/step | Real 8 ms/step | Real 8 tokens/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 21.17 | 5.60 | 34.62 | 25.28 | 21.28 | 3.46 | 34.89 | 19.69 |
| flashnext-4gpu | 19.52 | 3.25 | 68.67 | 24.67 | 19.35 | 2.86 | 81.50 | 18.29 |
| qwen4-tp2-xtx-iq8r | 10.60 | 3.48 | 23.56 | 25.28 | 10.42 | 2.50 | 22.31 | 16.38 |
| glimmer15-tp2-xtx-iq8r | 26.24 | 7.06 | 46.20 | 35.93 | 26.65 | 3.37 | 48.68 | 21.79 |
| glimmer15-tp3-iq8r | 24.02 | 7.06 | 53.47 | 35.93 | 24.21 | 3.37 | 57.32 | 22.51 |
| nemochonk-tp3-xtx | 11.40 | 3.86 | 26.88 | 29.68 | 11.03 | 2.28 | 21.60 | 15.17 |

Engine step counters are not measured engine decode throughput; no conversion is used as a substitute for output rate. The retained record reports zero failed requests and 4/4 repeat checks for each layout; NemoChonk's adaptive agreement was 4/4 with a separate fixed-window repeat. This is not reference top-1 agreement or a KLD test.
