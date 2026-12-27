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

Availability depends on the model, hardware and selected build. The [patch and component catalogue](ENHANCEMENTS.md) lists 76 current patch packages (59 validated, 12 untested and five diagnostic) and ten components, excluding archived patches. The catalogue describes the current source tree; not every listed package is included in the published bundle. The two separate experimental libraries, [RDNA2](../../../../engines/radiance/components/libr2d-exp/README.md) and [RDNA3](../../../../engines/radiance/components/libr3d-exp/README.md), are not shipped. Validated packages are not necessarily selected in every build. Each component's settings carry their own status.
[Features over plain Radiance](models/features.md) is the one table of what releases add, which configs use it and what proves it.

## Primary model performance

See the [primary model deployment table](../../../../README.md#primary-model-performance)
for GPU layouts, weight formats, and configured context and session limits.
Those limits are not a measurement of how many sessions can reach full context
at once.

Published bundle [2130.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.5.0), 27 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `26f10777`). The [2130.1.0 measurements](../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 207.4 | 2645 | 154.1 | 564.4 | 70.5 |
| flashnext-4gpu | 170.7 | 3885 | 119.2† | 256.7 | 32.1 |
| qwen4-tp2-xtx-iq8r | 300.3 | 6495 | 243.0 | 718.6 | 89.8 |
| glimmer15-tp2-xtx-iq8r (test layout) | 286.5 | 2761 | 115.8† | 359.6 | 45.0 |
| glimmer15-tp3-iq8r (test layout) | 283.3 | 2292 | 127.8 | 340.2 | 42.5 |
| nemochonk-tp3-xtx (earlier split) | 197.6 | 3935 | 197.2 | 662.7 | 82.8 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

† Includes a stall of about a second outside the decode steps, cause unknown; time and tokens per step were unchanged. 2130.4.0 measured 141.0 for Flash-Next and 128.7 for Glimmer on two cards.

The release measured the layouts it carried. Two of today's layouts are newer:

- `nemochonk-tp3-xtx` now splits its experts 214/214/84 and keeps a 16/8 cache. That holds 2,674,912 tokens
  instead of 1,048,640, and is about 7 to 10 % slower in the [paired runs](../../../evidence/2026-12-27-nck25/README.md): 183, 387 and
  583 tokens/s at 1, 4 and 8 clients against 198, 422 and 637.
- `glimmer15-tp3-iq8r-bf16i8` is `glimmer15-tp3-iq8r` with a 16/8 cache. The step times are level: 23.3, 38.1 and 59.5 ms
  at 1, 4 and 8 clients against 23.5, 38.3 and 59.9 ([GLM15](../../../planning/completed/run-glimmer-tp3/GLM15.md)).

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

The 2130.5.0 release includes [direct reads for the n-gram table](../../../../engines/radiance/patches/rad0146_rsc63_table_direct/SUMMARY.md) and the [remote expert helper](../../../../engines/radiance/components/moe-remote/README.md), [expert-first cache sizing](../../../../engines/radiance/patches/rad0144_rsc53_experts_first/SUMMARY.md), [idle expert-prefetch suppression](../../../../engines/radiance/patches/rad0140_rsc61_xp_idle/SUMMARY.md) and [KV-tier copy scheduling](../../../../engines/radiance/patches/rad0143_rsc61_kv_on_step/SUMMARY.md). The three-card 16/8 Glimmer layout became the production layout after this release. No model-level speed gain is claimed without a matching release measurement.

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records install and inference checks by bundle and layout. Some runs also
record prompt-processing speed, decode throughput and behavior under load.
Use those numbers only for the listed archive and preset. They do not
establish output quality or performance for untested configurations.
