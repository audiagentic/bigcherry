# BigCherry

The source pin is **Radiance 2.14.0**. See the [candidate comparison](docs/evidence/2026-12-29-rum79-radiance-2140/window.md) for performance, accepted losses and release checks.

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

The current published bundle is [2140.7.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.7.0) (30 December 2026), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

The current Qwen4 production layout uses two RX 7900 XTX cards and one R9700; the earlier two-card results are not applicable to it. Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified.

<details>
<summary>Historical release-test record (not current-release measurements)</summary>

<!-- generated:peaks -->
| Model and layout | Cards | Decode, t/s | Prefill, t/s | Shared KV cache, tokens | Longest session, tokens | Weights | KV cache type |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md)<br>`qwen27b-tp3-long-q8` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 783 (8 clients, repetitive text); everyday prompts 571 | 2,656 (1 client, 1K-token prompt) | 931,504 | 931,504 | IQ8R | bf16 keys, int8 values |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md)<br>`flashnext-4gpu` | Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT | 390 (8 clients, repetitive text); everyday prompts 382 | 3,351 (1 client, 35K-token prompt) | 947,836 | 524,288 | FP8, IQ4R experts | int8 |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md)<br>`qwen4-tp3-iq8r` | 2 x RX 7900 XTX and Radeon AI PRO R9700 | not measured yet with today's settings | - | - | - | IQ8R | int8 |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md)<br>`glimmer15-tp3-iq8r-bf16i8` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 710 (8 clients, repetitive text); everyday prompts 455 | 2,430 (1 client, 1K-token prompt) | 2,499,040 | 1,048,576 | IQ8R | bf16 keys, int8 values |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md)<br>`nemochonk-tp3-xtx` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 1,117 (8 clients, repetitive text); everyday prompts 599 | 3,842 (1 client, 34K-token prompt) | 2,674,912 | 1,048,576 | IQ8R, INT8 head, MXFP4 experts | bf16 keys, int8 values |

Peak figures of the release test of BC Radiance 2140.5.0, 30 December 2026, stock power. Tokens a second; the highest the test measured, with its clients and prompt.
<!-- /generated -->

</details>

These are the repository's production layouts, one for each model. Layouts are separate from the runtime release. Every one allows 8 sessions, and they share the cache. Qwen4 also
has test layouts with the smaller IQ4R-V4 container, on [two RX 7900 XTX](docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md) and on
[one R9700](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md).

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

The historical cache sizes in the release-test disclosure are what each start of that earlier test reported. They are limits, not a test with eight long sessions at once. The longest session is from [the context checks](docs/reference/engines/radiance/models/README.md).

All figures of each release test are in the [release measurements](docs/evidence/2026-11-24-gate-e-runs/README.md).

### Production layout changes of 29 December 2026

The current Flash-Next layout uses adaptive four-token drafting, two helper hand-off lanes and a learned expert ranking. Glimmer uses a shorter draft block under concurrent load. Earlier layout experiments and their limitations are linked from the [Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md) and [Glimmer](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md) pages. They do not establish a current-release speedup.

## Get started

1. [Choose a release or build Radiance](GETTING_STARTED.md).
2. [See Radiance layouts and release validation](docs/reference/engines/radiance/README.md).
3. [Find detailed build, serving and test documentation](docs/reference/README.md).
