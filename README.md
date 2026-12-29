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
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | `glimmer15-tp3-iq8r-bf16i8` | IQ8R | 1,048,576 | 2,426,400 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md) | `nemochonk-tp3-xtx` | IQ8R trunk / INT8 head / MXFP4 experts | 1,048,576 | 2,674,912 | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 |

These are the repository's production layouts, one for each model. Layouts are separate from the runtime release. Every one allows 8 sessions, and they share the cache. Qwen4 also
has test layouts with the smaller IQ4R-V4 container, on [two RX 7900 XTX](docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md) and on
[one R9700](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md).

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

The cache sizes are what a start reported ([sources](docs/reference/engines/radiance/models/README.md)). They are limits, not a test with eight long sessions at once.

### 2130.8.0 release measurements

Published bundle [2130.8.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.8.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [partial release measurements](docs/evidence/2026-12-28-radiance-2130.8.0/README.md) are from the published archive. Full Gate E qualification is not yet recorded. Earlier releases are retained in the [Gate E evidence](docs/evidence/2026-11-24-gate-e-runs/README.md).

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 194.7 | 2359 | 160.0 | 531.7 | 66.5 |
| flashnext-4gpu | 170.0 | 3845 | 139.5 | 248.4 | 31.1 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session qualification remain outstanding.

Bundle [2130.9.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.9.0) is newer; these tables have
no figures for it (its load checks are in the [Gate E evidence](docs/evidence/2026-11-24-gate-e-runs/README.md)).

### Production layout changes of 29 December 2026

Measured after the tables above and not part of them. Each figure compares one change with the layout just before it, so
they do not add up. The drafting changes need bundle 2130.9.0 or later.

- **Flash-Next drafting**, up to four tokens with adaptive depth: +6.5 to +23 % sampled throughput at 1 to 8
  clients; little and mixed at temperature 0 with several clients.
- **Flash-Next, two helper lanes**: 24 to 46 % less time a decode step at 2 to 8 clients, unchanged at 1.
- **Flash-Next, learned expert ranking**: 27K-token prose prompts read 8 to 9 % faster, measured on two excerpts of one
  novel only; code and decode level.
- **Glimmer short drafting**: +4 to +8 % at 4 clients, +10 to +19 % at 8, unchanged at 1.

Conditions, quality checks and their limits: [Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md#production-changes-of-29-december-2026),
[Muse Glimmer](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md#production-changes-of-29-december-2026).

The [earlier NemoChonk layout comparison](docs/evidence/2026-12-27-nck25/README.md) records the capacity and speed trade-off; it is not a current-release result.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
