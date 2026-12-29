# Radiance in BigCherry

The source pin is **Radiance 2.14.0**. See the [candidate comparison](../../../evidence/2026-12-29-rum79-radiance-2140/window.md) for performance, accepted losses and release checks.

BigCherry builds on upstream Radiance **v2.14.0** to run inference across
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

Availability depends on the model, hardware and selected build. The [patch and component catalogue](ENHANCEMENTS.md) lists 74 current patch packages (56 validated, 13 untested and five diagnostic) and 12 components, excluding archived patches. The catalogue describes the current source tree; not every listed package is included in the published bundle. The two separate experimental libraries, [RDNA2](../../../../engines/radiance/components/libr2d-exp/README.md) and [RDNA3](../../../../engines/radiance/components/libr3d-exp/README.md), are not shipped. Validated packages are not necessarily selected in every build. Each component's settings carry their own status.
[Features over plain Radiance](models/features.md) is the one table of what releases add, which configs use it and what proves it.

## Primary model performance

See the [primary model deployment table](../../../../README.md#primary-model-performance) for GPU layouts, precision and configured context limits. Those limits do not establish simultaneous full-context capacity.

Published bundle [2140.0.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.0.0), 29 December 2026; upstream Radiance 2.14.0 (`9de96b5faed138c869a36611e8f269d229454c4c`). The [release measurements](../../../evidence/2026-11-24-gate-e-runs/README.md) record Gate E passing on five production presets at layout revision `828949657`. Layouts are separate from the runtime; later layout changes are not covered.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| qwen27b-tp3-long-q8 | 192.7 | 2459 |
| flashnext-4gpu | 191.6 | 3297 |
| qwen4-tp2-xtx-iq8r | 279.7 | 6487 |
| glimmer15-tp3-iq8r-bf16i8 | 297.9 | 2251 |
| nemochonk-tp3-xtx | 187.7 | 3677 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 161.6 | 553.5 | 269.2 | 777.9 | 3.00 |
| flashnext-4gpu | 141.1 | 391.6 | 162.3 | 413.0 | 2.21 |
| qwen4-tp2-xtx-iq8r | 237.0 | 727.6 | 332.0 | 995.7 | 1.37 |
| glimmer15-tp3-iq8r-bf16i8 | 137.3 | 450.3 | 305.9 | 698.8 | 6.56 |
| nemochonk-tp3-xtx | 193.8 | 593.9 | 306.3 | 1086.1 | 3.10 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

For workload details, see [Qwen3.8-27B](models/metrics/qwen3.8-27b.md), [Flash-Next](models/metrics/qwen3.8-flash-next.md), [Qwen4-35B](models/metrics/qwen4-35b-a3b.md), [Glimmer](models/muse-glimmer-1.5-30b.md) and [NemoChonk](models/nemochonk-nano-95b-a7b.md).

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

Bundle 2130.8.0 adds matrix-core sliding-window decode for Glimmer's 16/8 cache on R9700, native XTX prefill for packed GQA6 attention, and a zero host expert pool when every rank can hold its experts. The serving front can select a model by request name and retain eligible conversation caches across swaps in RAM or on disk; large disk saves are attempted before stopping. See the [Glimmer kernel evidence](../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md), [XTX prefill evidence](../../../evidence/2026-12-28-glm11-prefill-gqa6/README.md), [expert memory evidence](../../../evidence/2026-12-27-nck27/README.md) and [serving component](../../../../engines/radiance/components/serving/README.md). These changes do not establish full strict loader and manifest qualification or a model-level speedup on this release.

Bundle 2130.10.0 adds automatic second helper lanes where pre-queueing is supported, counts their tables in the memory plan and keeps complete eligible conversation prefixes at stop within the RAM budget. Flash-Next's production layout uses two helper lanes and adaptive drafting up to four tokens; Glimmer shortens drafts under concurrent load. Optional dispatch timing is diagnostic only. See the [serving component](../../../../engines/radiance/components/serving/README.md) for mechanism and constraints. Strict loader and manifest integration remains subject to end-to-end qualification.

Bundle 2140.0.0 moves to upstream Radiance 2.14.0 and fixes the faults found while moving: an R9700 memory fault on long prompts, slower R9700 decode, and crashes in Glimmer and NemoChonk.

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
