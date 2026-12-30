# Qwen4 whole-expert controls, 30 December 2026

ENG29–ENG33. [Lab](../../../tools/lab/integrated/README.md). Qwen4 35B A3B IQ8R with the merged DFlash2 head. Model SHA256 0d1e5635e201971665c6e304e85fe039d8a2bbbe8d857a19f70318e9b0428494. BC Radiance 2140.7.1, stock power, exclusive GPU leases, ROCm 7.2.4. Source checkout 68d0a285e. The shipped TP3 layout answered 123 + 123 with 246. This sanity request proposed three tokens and accepted two.

Controlled runs use one client, 32,768 shared INT8 KV tokens, max length 32,768, max batched tokens 512, drafting off, no draft window override, n-grams in RAM, zero host KV. Each helper control uses a flat seed of 128 × 256 little-endian uint32 ones, round-robin placement, prequeue auto and no live moves. The rank-zero-only seed is excluded. Start A from qwen4-tp3-iq8r, B from qwen4-r9700-iq8r-2xtx-helpers. The TP2 helper control starts from qwen4-tp2-xtx-iq4r-r9700-helper with the same IQ8R file substituted. These compare complete topologies, including their kernel sets.

Median of three first attempts per short workload, 128 output tokens each. Decode in tokens/s. Last columns give first-token milliseconds for a 31,292-token retrieval and its repeat with 31,232 cached tokens. All returned ZX94173. Repeated short requests hit zero cached tokens. Each row starts a fresh server.

| Arm | Writing | Code | Cold | Repeat |
|---|---:|---:|---:|---:|
| A, TP3 86/86/84 | 147.13 | 146.67 | 6289 | 40 |
| B, R9700 and two XTX helpers | 104.43 | 104.27 | 6875 | 56 |
| B, second start | 104.06 | 103.93 | 6891 | 56 |
| A, second start | 147.13 | 146.61 | 6274 | 49 |
| TP2 XTX with R9700 helper, exploratory | 98.74 | 98.68 | 9316 | 74 |
| R9700 alone, split phase, exploratory | 121.25 | 109.65 | 29872 | 64 |
| XTX TP2 128/128, stock | 140.00 | 139.96 | 5703 | 41 |
| XTX TP2 128/128, split phase | 139.84 | 139.79 | 5718 | 48 |
| XTX TP2 128/128, trained order | 139.93 | 139.76 | 5653 | 43 |

A held 3440, 3440 and 3360 whole experts. Each B helper held 5120 slots (15.234 GiB) with prequeue active, and the engine held none. On the R9700 alone only 9122 of 10240 slots fit. The mover reported 182.12 GiB host to device over the run. The upstream link reported 16 GT/s ×4. This is a spill control.

The experimental architecture was compiled with the composed c67f4c5d1 headers and loaded only in private development copies of the 2140.7.1 runtime. The TP2 split-phase identity arm matched all 14 stock choices. The trained order changed 12 of 14 choices and showed no compelling speed gain. Reject it pending per-layer numerical comparison. Each arm reused the same measured memory plan for the same split. Isolate plan keys before promotion. The separate full-router training run produced 9,488 selections on each of 40 layers and 191,578 total in columns 128–255. Histogram SHA256 47743564b475696071fa09d69eea07d8ecc65fb18177656eb9f73df28b0279db.

The synthetic CPU check covers 360 routing cases with unique scores and exact integer products. It cannot establish native kernel or tie parity. The inventory mapped 41 features with no provider gaps. None of these checks qualifies in-process workers or Hy4.1.
