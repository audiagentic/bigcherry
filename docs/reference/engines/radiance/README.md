# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.13.0** to run inference across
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

Availability depends on the model, hardware and selected build. The [patch and component catalogue](ENHANCEMENTS.md) lists 71 current patch packages (51 validated, 15 untested and five diagnostic) and ten components, excluding archived patches. Eight components are in the published 2121.3.0 bundle; the two separate experimental libraries, [RDNA2](../../../../engines/radiance/components/libr2d-exp/README.md) and [RDNA3](../../../../engines/radiance/components/libr3d-exp/README.md), are not shipped. Validated packages are not necessarily selected in every build. Each component's settings carry their own status.
[Features over plain Radiance](models/features.md) is the one table of what releases add, which configs use it and what proves it.

## Primary model performance

See the [primary model deployment table](../../../../README.md#primary-model-performance)
for GPU layouts, weight formats, and configured context and session limits.
Those limits are not a measurement of how many sessions can reach full context
at once.

The [current-release measurements](../../../../README.md#current-release-measurements) cover bundle 2121.3.0, upstream 2.12.1. [Gate E](../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed for six presets.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-q8 | 220.1 | 2613 | 159.7 | 533.5 | 66.7 |
| flashnext-4gpu | 149.9 | 3911 | 136.4 | 203.0 | 25.4 |
| qwen4-tp2-xtx-iq8r | 291.9 | 5802 | 227.9 | 560.2 | 70.0 |
| glimmer15-tp2-xtx-iq8r | 271.6 | 2737 | 120.2 | 385.0 | 48.1 |
| glimmer15-tp3-iq8r | 287.0 | 2279 | 130.6 | 297.4 | 37.2 |
| nemochonk-tp3-xtx | 197.9 | 3586 | 196.2 | 424.7 | 53.1 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples.

For measured workload details, see [Qwen3.8-27B](models/metrics/qwen3.8-27b.md), [Qwen3.8-Flash-Next](models/metrics/qwen3.8-flash-next.md), [Qwen4-35B-A3B](models/metrics/qwen4-35b-a3b.md), [Muse Glimmer](models/muse-glimmer-1.5-30b.md) and [NemoChonk](models/nemochonk-nano-95b-a7b.md). KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.


## Choose a layout

Start with the [configuration examples](../../../../engines/radiance/configs/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

Rules for every kernel library we build or change: [kernel library rules](KERNEL_LIBRARIES.md).
How to write one, with the evidence: [kernel patterns](KERNEL_PATTERNS.md).

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), [Qwen4-35B-A3B](models/qwen4-35b-a3b.md),
[Muse Glimmer 1.5 30B](models/muse-glimmer-1.5-30b.md), [NemoChonk Nano 95B-A7B](models/nemochonk-nano-95b-a7b.md) and [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md).
[Context lengths](models/README.md) lists each model's window, how it is extended and what was tested.

## Release validation

The 2121.3.0 release includes [short-batch expert input reuse](../../../../engines/radiance/patches/rad0126_nck06_nemochonk/README.md), [narrower dense IQR kernel selection](../../../../engines/radiance/components/libr4d-bc/README.md) and a [helper startup wait fix](../../../../engines/radiance/components/moe-remote/README.md). No model-level performance gain is claimed without a matching release measurement.

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
