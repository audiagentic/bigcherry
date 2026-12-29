# BigCherry

The source pin is **Radiance 2.14.0**. See the [candidate comparison](docs/evidence/2026-12-29-rum79-radiance-2140/window.md) for performance, accepted losses and release checks.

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
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | `glimmer15-tp3-iq8r-bf16i8` | IQ8R | 1,048,576 | 2,426,400 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) | `nemochonk-tp3-xtx` | IQ8R trunk / INT8 head / MXFP4 experts | 1,048,576 | 2,674,912 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |

These are the repository's production layouts, one for each model. Layouts are separate from the runtime release. Every one allows 8 sessions, and they share the cache. Qwen4 also
has test layouts with the smaller IQ4R-V4 container, on [two RX 7900 XTX](docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md) and on
[one R9700](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md).

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

The cache sizes are what a start reported ([sources](docs/reference/engines/radiance/models/README.md)). They are limits, not a test with eight long sessions at once.

### 2130.10.0 release measurements

Published bundle [2130.10.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.10.0), 29 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [release measurements](docs/evidence/2026-12-29-radiance-2130.10.0/README.md) record Gate E passing on five production presets at layout revision `8ef171a4f`. Layouts are separate from the runtime; later layout changes are not covered.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| qwen27b-tp3-long-q8 | 199.8 | 2544 |
| flashnext-4gpu | 190.8 | 3256 |
| qwen4-tp2-xtx-iq8r | 283.1 | 6492 |
| glimmer15-tp3-iq8r-bf16i8 | 296.8 | 2321 |
| nemochonk-tp3-xtx | 188.6 | 3746 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 161.2 | 547.0 | 270.4 | 780.6 | 2.95 |
| flashnext-4gpu | 139.9 | 378.1 | 161.8 | 412.3 | 2.22 |
| qwen4-tp2-xtx-iq8r | 236.9 | 728.9 | 331.7 | 1000.7 | 1.37 |
| glimmer15-tp3-iq8r-bf16i8 | 135.5 | 425.8 | 305.3 | 684.7 | 6.84 |
| nemochonk-tp3-xtx | 182.0 | 582.0 | 308.9 | 1112.7 | 3.10 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. The 27B quick figures are from a separate quiet repeat of the same release; its original quick sample was affected by host load. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

### Production layout changes of 29 December 2026

The current Flash-Next layout uses adaptive four-token drafting, two helper hand-off lanes and a learned expert ranking. Glimmer uses a shorter draft block under concurrent load. Earlier layout experiments and their limitations are linked from the [Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) and [Glimmer](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) pages. They do not establish a current-release speedup.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
