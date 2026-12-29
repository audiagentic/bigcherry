# Radiance 2130.10.0 release measurements

29 December 2026. Published [bundle 2130.10.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.10.0), archive `0bea19cecf5c53c29d93ef0b240299a4`, payload `8e555ee00ef3e98a`, upstream Radiance 2.13.0 at `fdf733d9307ee462d1ac270973b7b7c18fde8609`, ROCm 7.2.4. Source: the [Gate E record](../2026-11-24-gate-e-runs/README.md), which records checksum, installation, verification, canary and clean stop. Layout revision [8ef171a4f](https://github.com/audiagentic/bigcherry/tree/8ef171a4f/layouts/radiance/production). All five listed presets passed; layouts are not packaged with the runtime.

## Layouts and settings

| Preset | Weights | Cards | KV format | Context configuration | Draft configuration |
| --- | --- | --- | --- | --- | --- |
| qwen27b-tp3-long-q8 | IQ8R | 2 × RX 7900 XTX + R9700 (TP3) | BF16 K / INT8 V | 930,752 shared (previously resolved) | DFlash 7, short block from 2 sequences |
| flashnext-4gpu | FP8 / IQ4R MoE | R9700 (TP1) + 2 × RX 7900 XTX + RX 6900 XT helpers | INT8 | 524,288 shared | adaptive MTP up to 4, traversal |
| qwen4-tp2-xtx-iq8r | IQ8R | 2 × RX 7900 XTX (TP2) | INT8 | 1,048,576 configured shared | DFlash2 3 |
| glimmer15-tp3-iq8r-bf16i8 | IQ8R | 2 × RX 7900 XTX + R9700 (TP3) | BF16 K / INT8 V | 1,048,576 per session; automatic shared pool | DFlash2 7, short block from 2 sequences |
| nemochonk-tp3-xtx | IQ8R trunk / INT8 head / MXFP4 experts | 2 × RX 7900 XTX + R9700 (TP3) | BF16 K / INT8 V | 1,048,576 per session; automatic shared pool | adaptive coupled MTP up to 3 |

All configure eight sessions sharing the cache. Automatic pool sizes and actual long-context occupancy were not established by the retained run record. These are configuration limits, not simultaneous full-context tests. The layout revision does not include Glimmer's subsequent coded exchange change.

## Quick samples

128-token completion of “The capital of France is” at temperature zero, tokens divided by client wall time. Prefill is a roughly 1,000-token prompt with one generated token.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| qwen27b-tp3-long-q8 | 199.8 | 2544 |
| flashnext-4gpu | 190.8 | 3256 |
| qwen4-tp2-xtx-iq8r | 283.1 | 6492 |
| glimmer15-tp3-iq8r-bf16i8 | 296.8 | 2321 |
| nemochonk-tp3-xtx | 188.6 | 3746 |

The 27B quick sample above is a **separate quiet repeat**, with the same layout and stored plan, not the initial Gate E sample (83.8 decode, 1,444 prefill, load average 16). The Gate E record also notes an intermediate repeat at 151.9 and 2,268. The quiet repeat was 199.8 and 2,544. Load-table figures below are the original Gate E measurements, not from that quiet repeat.

## Client load measurements

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 161.2 | 547.0 | 270.4 | 780.6 | 2.95 |
| flashnext-4gpu | 139.9 | 378.1 | 161.8 | 412.3 | 2.22 |
| qwen4-tp2-xtx-iq8r | 236.9 | 728.9 | 331.7 | 1000.7 | 1.37 |
| glimmer15-tp3-iq8r-bf16i8 | 135.5 | 425.8 | 305.3 | 684.7 | 6.84 |
| nemochonk-tp3-xtx | 182.0 | 582.0 | 308.9 | 1112.7 | 3.10 |

| Preset | Real 8 aggregate / submitted requests (t/s) | Real 1 first token (s) |
| --- | ---: | ---: |
| qwen27b-tp3-long-q8 | 68.4 | 0.12 |
| flashnext-4gpu | 47.3 | 0.10 |
| qwen4-tp2-xtx-iq8r | 91.1 | 0.05 |
| glimmer15-tp3-iq8r-bf16i8 | 53.2 | 0.20 |
| nemochonk-tp3-xtx | 72.8 | 0.11 |

Aggregate divided by eight is an arithmetic normalisation, not a measurement of individual stream throughput. Real and repetitive prompts are separate workloads; mixed-load first-token time is separate from the single-request sample. The retained record does not identify the complete load prompt/token mix or power telemetry.

## Engine counters, realistic workload

| Preset | 1 request ms/step | 1 request tokens/step | 8 requests ms/step | 8 requests tokens/step |
| --- | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 21.11 | 3.63 | 30.47 | 18.62 |
| flashnext-4gpu | 18.96 | 2.81 | 40.56 | 16.38 |
| qwen4-tp2-xtx-iq8r | 10.17 | 2.53 | 23.88 | 18.62 |
| glimmer15-tp3-iq8r-bf16i8 | 22.62 | 3.36 | 34.01 | 18.45 |
| nemochonk-tp3-xtx | 11.48 | 2.20 | 24.26 | 15.17 |

These are engine step counters, not client token rates. The retained record has four repeat checks passing for each preset. Reference KLD (divergence against an identified reference distribution), top-1 agreement, measured draft acceptance/depth, individual stream rates and maximum-context multi-session tests are not recorded for this release. Gate E does not establish those qualifications.
