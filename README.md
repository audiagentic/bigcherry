# BigCherry

BigCherry builds and tests inference engines for AMD GPUs, with **Radiance on mixed-generation Radeon systems** first:
an RDNA4 card can run the model while RDNA2 and RDNA3 cards handle selected experts. The source pin is
**Radiance 2.14.0**.

## Primary model performance

The current published bundle is [2140.9.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.9.2) (2 January 2027), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

The current Qwen4 production layout uses two RX 7900 XTX cards and one R9700; the earlier two-card results are not applicable to it. Current-release single-stream and concurrent throughput, prefill, latency, reference KLD, top-1 agreement, draft acceptance and maximum-context concurrency are not yet qualified.

<!-- generated:peaks -->
| Model and layout | Cards | Decode, t/s | Prefill, t/s | Shared KV cache, tokens | Longest session, tokens | Weights | KV cache type |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| [Qwen3.8-27B](docs/reference/engines/radiance/models/qwen3.8-27b.md)<br>`qwen27b-tp3-long-q8` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 783 (8 clients, repetitive text); everyday prompts 571 | 2,656 (1 client, 1K-token prompt) | 931,504 | 931,504 | IQ8R | bf16 keys, int8 values |
| [Qwen3.8-Flash-Next](docs/reference/engines/radiance/models/qwen3.8-flash-next.md)<br>`flashnext-4gpu` | Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT | not measured yet with today's settings | - | - | - | FP8, IQ4R experts | int8 |
| [Qwen4-35B-A3B](docs/reference/engines/radiance/models/qwen4-35b-a3b.md)<br>`qwen4-tp3-iq8r` | 2 x RX 7900 XTX and Radeon AI PRO R9700 | not measured yet with today's settings | - | - | - | IQ8R | int8 |
| [Muse Glimmer 1.5 30B](docs/reference/engines/radiance/models/muse-glimmer-1.5-30b.md)<br>`glimmer15-tp3-iq8r-bf16i8` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 710 (8 clients, repetitive text); everyday prompts 455 | 2,430 (1 client, 1K-token prompt) | 2,499,040 | 1,048,576 | IQ8R | bf16 keys, int8 values |
| [NemoChonk Nano 95B-A7B](docs/reference/engines/radiance/models/nemochonk-nano-95b-a7b.md)<br>`nemochonk-tp3-xtx` | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 1,117 (8 clients, repetitive text); everyday prompts 599 | 3,842 (1 client, 34K-token prompt) | 2,674,912 | 1,048,576 | IQ8R, INT8 head, MXFP4 experts | bf16 keys, int8 values |

Peak figures of the release test of BC Radiance 2140.5.0, 30 December 2026, stock power. Tokens a second; the highest the test measured, with its clients and prompt.
<!-- /generated -->

These are the repository's production layouts, one for each model. Layouts are separate from the runtime release. Every one allows 8 sessions, and they share the cache. Qwen4 also
has test layouts with the smaller IQ4R-V4 container, on [two RX 7900 XTX](docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md) and on
[one R9700](docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md).

For all models, native and extended lengths and what was tested, see
[Radiance models](docs/reference/engines/radiance/models/README.md).

Historical figures remain in the [release measurements](docs/evidence/2026-11-24-gate-e-runs/README.md).

## Get started

1. [Install a release or build Radiance](GETTING_STARTED.md).
2. [Choose a model and start it](docs/reference/engines/radiance/README.md#start-it).
3. [Find the build, serving and test documentation](docs/reference/README.md).

## What BigCherry adds

- **[Use different generations of Radeon GPUs together.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#splitting-across-cards)**
- **[Put experts on helper cards.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#experts-and-helpers)** Large models use the memory of every card.
- **[Keep long conversations.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#cache-and-sessions)** Compact caches, reusable prompt prefixes and a cache in RAM.
- **[Draft several tokens at a time.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#drafting)**
- **[Serve from one config.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#serving-and-operations)** `bc-serve` checks memory and starts, swaps and stops models.
- **[Add kernels for AMD cards.](docs/reference/engines/radiance/BIGCHERRY_FEATURES.md#kernels)** Including compressed weight formats such as IQR and IQ8R.

llama.cpp is parked (deprecated); its [engineering reference](docs/reference/engines/llamacpp/README.md) is retained. The
[patch and component catalogue](docs/reference/engines/radiance/ENHANCEMENTS.md) lists each package and its validation
status. Availability depends on the model, hardware and selected build.
