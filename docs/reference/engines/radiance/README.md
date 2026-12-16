# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.9.0** to run inference across
mixed-generation AMD GPUs. An RDNA4 card can run the engine while RDNA2
and RDNA3 helpers process selected experts. The right layout depends on
the model, VRAM and bandwidth across the cards.

## What BigCherry adds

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

Decode and prompt processing are reported separately. Each row names its release; follow the model link for the
layout diagrams and settings of every config, and the metrics link for the full tables and evidence.

| Model and config | Precision | Topology | Release | Decode, 1 stream | Decode, 4 streams | Prefill or time to first token | Metrics |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [Qwen3.8-27B](models/qwen3.8-27b.md), `qwen27b-tp3-q8` | IQ8R | 3 engine GPUs (TP3): 2 × RX 7900 XTX + R9700 | 2090.27.5 | 214.8 tok/s | not measured | prefill about 2,435 tok/s at about 1,000 tokens | [27B](models/metrics/qwen3.8-27b.md) |
| [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md), `flashnext-4gpu` | FP8 / IQ4R MoE | 1 engine GPU (R9700); helpers: 2 × RX 7900 XTX + RX 6900 XT | 2090.27.5 | 134.5 tok/s | not measured | prefill about 3,749 tok/s at about 1,000 tokens | [Flash-Next](models/metrics/qwen3.8-flash-next.md) |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md), `qwen4-r9700-iq4r` | IQ4R-V4 | 1 engine GPU (R9700) | 2090.27.5 | 267 to 282 tok/s | 429 to 464 tok/s | time to first token 0.86 s at 8K, 1.75 s at about 16K tokens | [Qwen4](models/metrics/qwen4-35b-a3b.md) |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md), `qwen4-tp2-xtx-iq4r` | IQ4R-V4 | 2 engine GPUs (TP2): 2 × RX 7900 XTX | 2090.27.5 | 232 to 262 tok/s | 346 tok/s | time to first token 1.45 s at 8K, 2.92 s at about 16K tokens | [Qwen4](models/metrics/qwen4-35b-a3b.md) |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b.md), `qwen4-tp2-xtx-iq8r` | IQ8R | 2 engine GPUs (TP2): 2 × RX 7900 XTX | 2090.27.1 | about 180 tok/s | 328 tok/s | time to first token 1.42 s at 8K, 4.87 s at about 16K tokens | [Qwen4](models/metrics/qwen4-35b-a3b.md) |

The 27B and Flash-Next figures are the [release gate's](../../../evidence/2026-11-24-gate-e-runs/README.md)
single-stream runs (a 128-token completion, and a prompt of about 1,000 tokens), not capacity measurements. The
Qwen4 figures are stream-bench sessions through the managed start
([summary](../../../evidence/2026-12-16-qwen4-serving-summary/README.md)); their single-stream rate follows draft
acceptance and the 4-stream figure is an aggregate.

Each config's context per session and session count are shipped configuration limits, not measured simultaneous
full-context capacity. Actual capacity depends on available GPU and host memory.

## Choose a layout

Start with the [configuration examples](../../../../engines/radiance/configs/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md),
[Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md) and [Qwen4-35B-A3B](models/qwen4-35b-a3b.md).
Each model page lists its configs; each config page has a diagram of which card does what.

## Release validation

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records which bundles passed installation and basic inference on 27B and
Flash-Next. These checks do not measure throughput or output quality.
Throughput and quality benchmarks for the current published bundle are not
available here; candidate measurements are kept in the technical evidence.
