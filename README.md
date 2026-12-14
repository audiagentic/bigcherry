# BigCherry

BigCherry builds and tests inference engines for AMD GPUs. The focus is
**Radiance on mixed-generation Radeon systems**: an RDNA4 card can run the
model while RDNA2 and RDNA3 cards handle selected experts.

## What BigCherry adds

- **Use different generations of Radeon GPUs together.** Run the model on newer hardware while older cards contribute useful processing power.
- **Share large models across cards.** Split model calculations across GPUs, or send selected expert calculations to helper cards according to available memory and bandwidth.
- **Store models more compactly.** Additional low-precision kernels, including IQR and IQ8R, support compressed model weights.
- **Process long prompts more efficiently.** Overlap prompt processing across GPUs and improve how cards exchange intermediate results.
- **Handle several requests together.** Control how competing prompts are processed so long requests need not monopolise the engine.
- **Use memory more efficiently.** Compact attention caches, reusable prompt prefixes and memory tiering help manage long conversations and multiple sessions.
- **Generate tokens in groups.** Speculative decoding enhancements help supported models propose and verify several tokens at a time.
- **Simplify model setup.** Serving tools check memory requirements and record configurations for reuse. Full strict loader and manifest integration remains subject to end-to-end qualification.
- **Investigate performance.** Optional diagnostic builds help identify bottlenecks and understand expert routing; these are not default production features.

Availability depends on the model, hardware and selected build. See the [patch and component catalogue](docs/reference/engines/radiance/ENHANCEMENTS.md) for details and validation status.

## Primary model performance

| Model | Shipped GPU layout |
| --- | --- |
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md) | Radeon AI PRO R9700 and two RX 7900 XTX |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) | R9700, two RX 7900 XTX and RX 6900 XT |

Current-release prefill and decode speeds (tokens/s), time to first token and
output-quality measurements are not yet verified for publication here.
Installation and basic inference checks are not performance benchmarks.
See the model pages for measured results as they become qualified.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
