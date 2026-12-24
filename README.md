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
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) | FP8 / IQ4R MoE | 262,144 | 8 | 1 engine GPU (TP1): R9700; 3 remote expert helpers: 2 × RX 7900 XTX + RX 6900 XT |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ4R-V4 | 1,048,576 | 4 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (dual XTX, IQ8R)](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ8R | 262,144 | 4 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (single GPU)](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md) | IQ4R-V4 | 393,216 | 4 | 1 engine GPU (TP1): Radeon AI PRO R9700; no remote helpers |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | IQ8R | 1,048,576 | 8 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) | IQ8R trunk / INT8 head / MXFP4 experts | 1,048,576 | 4 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700; no remote helpers |

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

These are shipped configuration limits or previously resolved limits for automatic sizing, not measured simultaneous full-context capacity. Sessions share the cache; actual capacity depends on available GPU and host memory.

### Current-release measurements

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). The [exact-release Gate E evidence](docs/evidence/2026-12-24-radiance-2121.3.0/README.md) passed on all six presets.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-q8 | 220.1 | 2613 | 159.7 | 533.5 | 66.7 |
| flashnext-4gpu | 149.9 | 3911 | 136.4 | 203.0 | 25.4 |
| qwen4-tp2-xtx-iq8r | 291.9 | 5802 | 227.9 | 560.2 | 70.0 |
| glimmer15-tp2-xtx-iq8r | 271.6 | 2737 | 120.2 | 385.0 | 48.1 |
| glimmer15-tp3-iq8r | 287.0 | 2279 | 130.6 | 297.4 | 37.2 |
| nemochonk-tp3-xtx | 197.9 | 3586 | 196.2 | 424.7 | 53.1 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
