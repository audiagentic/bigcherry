# BigCherry

BigCherry builds and tests inference engines for AMD GPUs. The focus is
**Radiance on mixed-generation Radeon systems**: an RDNA4 card can run the
model while RDNA2 and RDNA3 cards handle selected experts.

## What BigCherry adds

- **[Use different generations of Radeon GPUs together.](docs/reference/engines/radiance/FEATURES.md#mixed-generation-gpus)** Run the model on newer hardware while older cards contribute useful processing power.
- **[Share large models across cards.](docs/reference/engines/radiance/FEATURES.md#distributed-inference)** Split model calculations across GPUs, or send selected expert calculations to helper cards according to available memory and bandwidth.
- **[Store models more compactly.](docs/reference/engines/radiance/FEATURES.md#model-compression)** Additional low-precision kernels, including IQR and IQ8R, support compressed model weights.
- **[Process long prompts more efficiently.](docs/reference/engines/radiance/FEATURES.md#prompt-processing)** Overlap prompt processing across GPUs and improve how cards exchange intermediate results.
- **[Handle several requests together.](docs/reference/engines/radiance/FEATURES.md#concurrent-requests)** Control how competing prompts are processed so long requests need not monopolise the engine.
- **[Use memory more efficiently.](docs/reference/engines/radiance/FEATURES.md#memory-management)** Compact attention caches, reusable prompt prefixes and memory tiering help manage long conversations and multiple sessions.
- **[Generate tokens in groups.](docs/reference/engines/radiance/FEATURES.md#speculative-decoding)** Speculative decoding enhancements help supported models propose and verify several tokens at a time.
- **[Simplify model setup.](docs/reference/engines/radiance/FEATURES.md#simplified-setup)** Serving tools check memory requirements and record configurations for reuse. Full strict loader and manifest integration remains subject to end-to-end qualification.
- **[Investigate performance.](docs/reference/engines/radiance/FEATURES.md#performance-diagnostics)** Optional diagnostic builds help identify bottlenecks and understand expert routing; these are not default production features.

Availability depends on the model, hardware and selected build. See the [patch and component catalogue](docs/reference/engines/radiance/ENHANCEMENTS.md) for details and validation status.

## Primary model performance

| Model | Precision | Context per session (tokens) | Configured sessions | Deployment topology |
| --- | --- | ---: | ---: | --- |
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md) | IQ8R | 930,752 | 8 | 3 engine GPUs (TP3): R9700 + 2 × RX 7900 XTX; no remote helpers |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) | FP8 / IQ4R MoE | 524,288 | 8 | 1 engine GPU (TP1): R9700; 3 remote expert helpers: 2 × RX 7900 XTX + RX 6900 XT |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ4R-V4 | 1,048,576 | 8 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (dual XTX, IQ8R)](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ8R | 1,048,576 | 8 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (single GPU)](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md) | IQ4R-V4 | 1,048,576 | 8 | 1 engine GPU (TP1): Radeon AI PRO R9700; no remote helpers |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | IQ8R | 1,048,576 | 8 | 3 engine GPUs (TP3) with 2 × RX 7900 XTX and 1 × R9700, no remote helpers |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) | IQ8R trunk / INT8 head / MXFP4 experts | 1,048,576 | 8 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700; no remote helpers |

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

These are shipped configuration limits or previously resolved limits for automatic sizing, not measured simultaneous full-context capacity. Sessions share the cache; actual capacity depends on available GPU and host memory.

### Current-release measurements

Published bundle [2130.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.5.0), 27 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](docs/evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `26f10777`). The [2130.1.0 measurements](docs/evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 207.4 | 2645 | 154.1 | 564.4 | 70.5 |
| flashnext-4gpu | 170.7 | 3885 | 119.2† | 256.7 | 32.1 |
| qwen4-tp2-xtx-iq8r | 300.3 | 6495 | 243.0 | 718.6 | 89.8 |
| glimmer15-tp2-xtx-iq8r | 286.5 | 2761 | 115.8† | 359.6 | 45.0 |
| glimmer15-tp3-iq8r (test layout) | 283.3 | 2292 | 127.8 | 340.2 | 42.5 |
| nemochonk-tp3-xtx | 197.6 | 3935 | 197.2 | 662.7 | 82.8 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

† Includes a stall of about a second outside the decode steps, cause unknown; time and tokens per step were unchanged. 2130.4.0 measured 141.0 for Flash-Next and 128.7 for Glimmer on two cards.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
