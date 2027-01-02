# Radiance in BigCherry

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

Availability depends on the model, hardware and selected build. The [patch and component catalogue](ENHANCEMENTS.md) lists the current patch packages and components with their status. The catalogue describes the current source tree; not every listed package is included in the published bundle. The two separate experimental libraries, [RDNA2](../../../../engines/radiance/components/libr2d-exp/README.md) and [RDNA3](../../../../engines/radiance/components/libr3d-exp/README.md), are not shipped. Validated packages are not necessarily selected in every build. Each component's settings carry their own status. The current source inventory has 78 patches (59 validated, 14 untested and five diagnostic) and 12 components.
[Features over plain Radiance](models/features.md) is the one table of what releases add, which configs use it and what proves it.

## Primary model performance

The current published bundle is [2140.9.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.9.2) (2 January 2027), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

The [primary model deployment table](../../../../README.md#primary-model-performance) and [model index](models/README.md) identify the layouts and configured context limits. Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified.

Qwen4 now uses the three-card IQ8R layout `qwen4-tp3-iq8r` (two RX 7900 XTX and one R9700), with whole experts split 86/86/84 and three draft tokens. Release 2140.7.0 is the minimum for its unequal-vocabulary drafter rescoring. The earlier two-card measurements and the development three-card experiments do not qualify that release.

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

Bundle 2140.6.0 adds a target of up to 144 retained conversation snapshots for the 27B under the tier-first policy, limited by available pinned RAM. This was checked offline, not with a new card run. Bundle 2140.7.0 includes the three-card Qwen4 draft vocabulary correction; short draft blocks remain experimental. See the [Qwen4 model page](models/qwen4-35b-a3b.md) and the [serving component](../../../../engines/radiance/components/serving/README.md).

Bundle 2140.7.1 adds recovery of a single unresolved native power journal on the next power-applying start, when the owner lock is held and the GPUs are idle. Bundle 2140.7.2 preserves declared native INT8 KV row widths, including latent KV groups. The [patch detail](../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md) records the regression check. Hy4.1-Flash three- and four-card experiments remain lab-only. Four-card qualification was stopped after recurring GPU faults; the cause remains unresolved. See the [prefill qualification record](../../../evidence/2027-01-01-hy41-native-prompt/README.md) and [fault comparison](../../../evidence/2027-01-01-hy41-fault-window/README.md). Neither qualifies a production layout or the released bundle.

Bundle 2140.8.0 generalises whole-expert placement with `expert-split` for Qwen4, Flash-Next and Hy4.1, replacing rad0101. Bundle 2140.9.2 includes the optional in-engine helper mode and its memory planning and reporting fixes. `flashnext-4gpu` selects it since 2 January 2027; later bundles always run the helpers inside the engine, and a bundle up to 2140.10 starts one helper process a card for a layout that does not ask for it. Flash-Next comparisons found equal speed and identical top-20 probabilities on eight greedy prompts. A lost helper was simulated on the cards; one that really crashes has not been tested. See the [expert-split patch](../../../../engines/radiance/patches/rad0155_expert_split/SUMMARY.md), [helper component](../../../../engines/radiance/components/moe-remote/README.md) and [qualification record](../../../planning/active/tuning-radiance-engine/ENG29.md). The separate Hy4.1 lab control and exchange launch failure are recorded in [ENG39 evidence](../../../evidence/2027-01-02-eng39-attention/README.md); they do not qualify a released configuration.

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
