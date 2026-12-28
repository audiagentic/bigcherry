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

| Model | Layout | Precision | Longest session (tokens) | Shared cache (tokens) | Cards |
| --- | --- | --- | ---: | ---: | --- |
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md) | `qwen27b-tp3-long-q8` | IQ8R | 930,752 | 930,752 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) | `flashnext-4gpu` | FP8 / IQ4R MoE | 524,288 | 524,288 | 1 engine GPU (TP1): R9700; 3 expert helpers: 2 × RX 7900 XTX + RX 6900 XT |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | `qwen4-tp2-xtx-iq8r` | IQ8R | 1,048,576 | 1,048,688 | 2 engine GPUs (TP2): 2 × RX 7900 XTX |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | `glimmer15-tp3-iq8r-bf16i8` | IQ8R | 1,048,576 | 2,428,464 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) | `nemochonk-tp3-xtx` | IQ8R trunk / INT8 head / MXFP4 experts | 1,048,576 | 2,674,912 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |

These are the production layouts, one for each model. Every one allows 8 sessions, and they share the cache. Qwen4 also
has test layouts with the smaller IQ4R-V4 container, on [two RX 7900 XTX](docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md) and on
[one R9700](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md).

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

The cache sizes are what a start reported ([sources](docs/reference/engines/radiance/models/README.md)). They are limits, not a test with eight long sessions at once.

### Current-release measurements

Published bundle [2130.6.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.6.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](docs/evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `90b9e75e`) on its second run: the first failed when NemoChonk hung on its first request, seen once in 13 starts, deferred until it recurs ([RSC65](docs/planning/completed/run-serving-configuration/RSC65.md)). The [2130.1.0 measurements](docs/evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 206.9 | 2726 | 153.8 | 564.1 | 70.5 |
| flashnext-4gpu | 170.8 | 3870 | 140.9 | 257.5 | 32.2 |
| qwen4-tp2-xtx-iq8r | 299.1 | 6461 | 243.5 | 718.5 | 89.8 |
| glimmer15-tp3-iq8r-bf16i8 | 306.6 | 2549 | 136.5 | 369.2 | 46.2 |
| glimmer15-tp3-iq8r (test layout) | 290.0 | 2309 | 126.6 | 358.3 | 44.8 |
| nemochonk-tp3-xtx | 198.0 | 3889 | 182.6 | 574.1 | 71.8 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

NemoChonk's split of 214/214/84 experts with a 16/8 cache holds 2,674,912 tokens instead of 1,048,640, and is
about 7 to 10 % slower than the earlier split in the [paired runs](docs/evidence/2026-12-27-nck25/README.md).

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
