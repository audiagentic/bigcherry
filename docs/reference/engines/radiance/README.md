# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.9.0** to run inference across
mixed-generation AMD GPUs. An RDNA4 card can run the engine while RDNA2
and RDNA3 helpers process selected experts. The right layout depends on
the model, VRAM and bandwidth across the cards.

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

Availability depends on the model, hardware and selected build. See the [patch and component catalogue](ENHANCEMENTS.md) for details and validation status.

## Primary model performance

| Model | Shipped GPU layout |
| --- | --- |
| [Qwen3.8-27B](models/qwen3.8-27b.md) | Radeon AI PRO R9700 and two RX 7900 XTX |
| [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md) | R9700, two RX 7900 XTX and RX 6900 XT |

Current-release prefill and decode speeds (tokens/s), time to first token and
output-quality measurements are not yet verified for publication here.
Installation and basic inference checks are not performance benchmarks.
See the model pages for measured results as they become qualified.

## Choose a layout

Start with the [configuration examples](../../../../engines/radiance/configs/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md)
and [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md).

## Release validation

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records which bundles passed installation and basic inference on 27B and
Flash-Next. These checks do not measure throughput or output quality.
Throughput and quality benchmarks for the current published bundle are not
available here; candidate measurements are kept in the technical evidence.
