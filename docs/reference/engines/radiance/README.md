# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.12.0** to run inference across
mixed-generation AMD GPUs. An RDNA4 card can run the engine while RDNA2
and RDNA3 helpers process selected experts. The right layout depends on
the model, VRAM and bandwidth across the cards.

## What BigCherry adds

Run `PYTHONPATH=tools python -m bigcherry feature-report --inventory`
to see upstream options alongside BigCherry providers. The
[feature review guide](../../../guides/RADIANCE_EXTENSIONS.md#review-features-before-creating-a-config)
also covers an unfamiliar container and verified diagnostics from a run.

- **[Use different generations of Radeon GPUs together.](FEATURES.md#mixed-generation-gpus)** Run the model on newer hardware while older cards contribute useful processing power.
- **[Share large models across cards.](FEATURES.md#distributed-inference)** Split model calculations across GPUs, or send selected expert calculations to helper cards according to available memory and bandwidth.
- **[Store models more compactly.](FEATURES.md#model-compression)** Additional low-precision kernels, including IQR and IQ8R, support compressed model weights.
- **[Process long prompts more efficiently.](FEATURES.md#prompt-processing)** Overlap prompt processing across GPUs and improve how cards exchange intermediate results.
- **[Handle several requests together.](FEATURES.md#concurrent-requests)** Control how competing prompts are processed so long requests need not monopolise the engine.
- **[Use memory more efficiently.](FEATURES.md#memory-management)** Compact attention caches, reusable prompt prefixes and memory tiering help manage long conversations and multiple sessions.
- **[Generate tokens in groups.](FEATURES.md#speculative-decoding)** Speculative decoding enhancements help supported models propose and verify several tokens at a time.
- **[Simplify model setup.](FEATURES.md#simplified-setup)** Serving tools check memory requirements and record configurations for reuse. Full strict loader and manifest integration remains subject to end-to-end qualification.
- **[Investigate performance.](FEATURES.md#performance-diagnostics)** Optional diagnostic builds help identify bottlenecks and understand expert routing; these are not default production features.

Availability depends on the model, hardware and selected build. See the [patch and component catalogue](ENHANCEMENTS.md) for details and validation status.

## Primary model performance

See the [primary model deployment table](../../../../README.md#primary-model-performance)
for GPU layouts, weight formats, and configured context and session limits.
Those limits are not a measurement of how many sessions can reach full context
at once.

There is no verified performance and output-quality comparison for all three
models on the current published bundle. Release tests cover specific layouts,
which may use different presets or weight formats from the deployment table.

For release-labelled measurements and their test conditions, see the metrics
for [Qwen3.8-27B](models/metrics/qwen3.8-27b.md),
[Qwen3.8-Flash-Next](models/metrics/qwen3.8-flash-next.md) and
[Qwen4-35B-A3B](models/metrics/qwen4-35b-a3b.md).

## Choose a layout

Start with the [configuration examples](../../../../engines/radiance/configs/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md) and [Qwen4-35B-A3B](models/qwen4-35b-a3b.md).
Each model page lists its configs; each config page has a diagram of which card does what.

Another shipped option is [Muse Glimmer 1.5 30B IQ8R](../../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml).
Choose two RX 7900 XTX cards (TP2) or [two XTX cards plus an R9700 (TP3)](../../../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml).
Both presets configure 262,144 tokens per session and eight session slots. These are settings, not a
measurement of simultaneous full-context capacity.

## Release validation

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
