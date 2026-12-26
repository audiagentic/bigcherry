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

Availability depends on the model, hardware and selected build. The [patch and component catalogue](ENHANCEMENTS.md) lists 73 current patch packages (54 validated, 14 untested and five diagnostic) and ten components, excluding archived patches. The catalogue describes the current source tree; not every listed package is included in the published bundle. The two separate experimental libraries, [RDNA2](../../../../engines/radiance/components/libr2d-exp/README.md) and [RDNA3](../../../../engines/radiance/components/libr3d-exp/README.md), are not shipped. Validated packages are not necessarily selected in every build. Each component's settings carry their own status.
[Features over plain Radiance](models/features.md) is the one table of what releases add, which configs use it and what proves it.

## Primary model performance

See the [primary model deployment table](../../../../README.md#primary-model-performance)
for GPU layouts, weight formats, and configured context and session limits.
Those limits are not a measurement of how many sessions can reach full context
at once.

Published bundle [2130.1.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.1.0), 25 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../evidence/2026-12-25-radiance-2130.1.0/README.md) passed for the listed presets (archive `d401103f`).

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 205.6 | 2704 | 152.8 | 498.0 | 62.3 |
| flashnext-4gpu | 167.0 | 3892 | 141.1 | 216.0 | 27.0 |
| qwen4-tp2-xtx-iq8r | 284.6 | 5802 | 228.9 | 688.9 | 86.1 |
| glimmer15-tp2-xtx-iq8r | 267.3 | 2717 | 117.4 | 369.6 | 46.2 |
| glimmer15-tp3-iq8r | 284.1 | 2279 | 127.1 | 325.6 | 40.7 |
| nemochonk-tp3-xtx | 204.3 | 4090 | 195.8 | 644.1 | 80.5 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

For measured workload details, see [Qwen3.8-27B](models/metrics/qwen3.8-27b.md), [Qwen3.8-Flash-Next](models/metrics/qwen3.8-flash-next.md), [Qwen4-35B-A3B](models/metrics/qwen4-35b-a3b.md), [Muse Glimmer](models/muse-glimmer-1.5-30b.md) and [NemoChonk](models/nemochonk-nano-95b-a7b.md).


## Choose a layout

Start with the [configuration examples](../../../../layouts/radiance/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

Rules for every kernel library we build or change: [kernel library rules](KERNEL_LIBRARIES.md).
How to write one, with the evidence: [kernel patterns](KERNEL_PATTERNS.md).

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), [Qwen4-35B-A3B](models/qwen4-35b-a3b.md),
[Muse Glimmer 1.5 30B](models/muse-glimmer-1.5-30b.md), [NemoChonk Nano 95B-A7B](models/nemochonk-nano-95b-a7b.md) and [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md).
[Context lengths](models/README.md) lists each model's window, how it is extended and what was tested.

## Release validation

The 2130.1.0 release includes [incremental return of lent KV memory during prefill](../../../../engines/radiance/patches/rad0136_prefill_loan_return/SUMMARY.md), [actual per-rank memory reporting and spill classification](../../../../engines/radiance/patches/rad0074_session_beyond_pool/README.md) and [prefix cache corrections](../../../../engines/radiance/patches/rad0082_kv_cache_method/SUMMARY.md). No model-level performance gain is claimed without a matching release measurement.

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
