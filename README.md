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
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md) | IQ8R | 819,200 | 8 | 3 engine GPUs (TP3): R9700 + 2 × RX 7900 XTX; no remote helpers |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) | FP8 / IQ4R MoE | 262,144 | 8 | 1 engine GPU (TP1): R9700; 3 remote expert helpers: 2 × RX 7900 XTX + RX 6900 XT |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ4R-V4 | 65,536 | 4 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (dual XTX, IQ8R)](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | IQ8R | 262,144 | 4 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| [Qwen4-35B-A3B (single GPU)](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md) | IQ4R-V4 | 393,216 | 4 | 1 engine GPU (TP1): Radeon AI PRO R9700; no remote helpers |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | IQ8R | 262,144 | 8 | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

These are shipped configuration limits, not measured simultaneous full-context capacity. Actual capacity depends on available GPU and host memory.

### Current-release measurements

Bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), upstream Radiance 2.11.0, 22 December 2026. [Release gate](docs/evidence/2026-11-24-gate-e-runs/README.md), stock power, 128-token temperature-0 completion; eight-request aggregate on real text is a separate workload. Host load overlapped the gate, so these are observations rather than controlled peak-speed benchmarks.

| Tested preset (see model page for topology and context) | Single-stream client decode (tok/s) | Eight-request real-text aggregate (tok/s) |
| --- | ---: | ---: |
| [Qwen3.8-27B IQ8R, TP3 short preset](docs/reference/engines/radiance/models/qwen3.8-27b.md) | 219.4 | 511.4 |
| [Qwen4-35B-A3B IQ8R, TP2](docs/reference/engines/radiance/models/qwen4-35b-a3b.md) | 250.3 | 525.1 |
| [Muse Glimmer 1.5 30B IQ8R, TP2](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) | 263.5 | 275.6 |

Short-prompt prefill (~1,000 tokens): 27B TP3 2,696 tok/s; Glimmer TP2 2,730 tok/s. Flash-Next speed and Qwen4 short-prefill results were explicitly marked functional-only by the gate; no qualified speeds are published for those workloads. Current-release quality and long-context capacity measurements are missing. See the linked model pages for workload and engine-step details.


## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
