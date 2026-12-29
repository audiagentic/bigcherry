# BigCherry Radiance

An inference server for AMD graphics cards, made for PCs with several unlike cards and no P2P between them.

This is a modified build of [Radiance](UPSTREAM_README) UPSTREAM_VERSION, not the original. Radiance supplies the engine, the API and most
of the kernels. BigCherry adds its own kernels, ways to divide a model over mixed cards, a cache that keeps conversations
in main memory, and faster drafting. This branch is release RELEASE.

## Models

Our best tested setup for each model. Each page has a diagram, settings and limits.

<!-- generated:models -->
| Model | Cards | One client | Eight clients together |
| --- | --- | ---: | ---: |
| [Qwen3.8-27B](bigcherry/docs/models/qwen3.8-27b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 161 | 536 |
| [Qwen3.8-Flash-Next](bigcherry/docs/models/qwen3.8-flash-next.md) | Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT | 140 | 388 |
| [Qwen4-35B-A3B](bigcherry/docs/models/qwen4-35b-a3b.md) | 2 x RX 7900 XTX | 237 | 738 |
| [Muse Glimmer 1.5 30B](bigcherry/docs/models/muse-glimmer-1.5-30b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 136 | 432 |
| [NemoChonk Nano 95B-A7B](bigcherry/docs/models/nemochonk-nano-95b-a7b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 182 | 597 |

Tokens a second on everyday prompts. BC Radiance 2130.9.0, 29 December 2026, stock power.
<!-- /generated -->

Figures are taken at stock power; we run the cards on a lower, more efficient power profile day to day.

Our cards are two RX 7900 XTX (24 GB), one Radeon AI PRO R9700 (32 GB) and one RX 6900 XT (16 GB) in a single PC. They cannot
read each other's memory; everything between them goes through main memory.

## What BigCherry adds

| Group | In short |
| --- | --- |
| [Splitting across cards](bigcherry/docs/BIGCHERRY_FEATURES.md#splitting-across-cards) | one model over two or three cards, also unequal ones |
| [Without P2P](bigcherry/docs/without-p2p.md) | what the exchange through main memory costs and how we made it faster |
| [Experts and helpers](bigcherry/docs/BIGCHERRY_FEATURES.md#experts-and-helpers) | extra cards compute experts for the main card |
| [Cache and sessions](bigcherry/docs/BIGCHERRY_FEATURES.md#cache-and-sessions) | longer conversations, and their return from main memory |
| [Drafting](bigcherry/docs/BIGCHERRY_FEATURES.md#drafting) | several tokens a step, with a depth that adjusts itself |
| [Serving and operations](bigcherry/docs/BIGCHERRY_FEATURES.md#serving-and-operations) | replies keep flowing while prompts are read; clean stop and restart |
| [Kernels](bigcherry/docs/BIGCHERRY_FEATURES.md#kernels) | kernels chosen for each card |

## Build

You need Linux, the ROCm SDK, CMake, Ninja, a C++20 compiler, Python 3 and the FFmpeg development files. From the root of this
clone:

```sh
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build
export RADIANCE_HOME="$(realpath ../build/radiance_home)"
```

`--targets` builds for fewer cards and is much faster. We test RDNA4 (gfx1201), RDNA3 (gfx1100) and RDNA2 (gfx1030, as a
helper). [More about the build](bigcherry/README.md).

## Start a model

Copy the settings from a model page to a file, set your paths, check it and start it:

```sh
$RADIANCE_HOME/bin/bc-serve explain mymodel --native-config mymodel.yaml
$RADIANCE_HOME/bin/bc-serve serve mymodel --native-config mymodel.yaml
```

The server speaks the OpenAI and Anthropic APIs. For everything else, such as other models and converting
checkpoints, see [upstream's README](UPSTREAM_README).

## Changes and licence

This branch is generated at each release from [BigCherry](https://github.com/audiagentic/bigcherry); please send changes there. Radiance is
Apache-2.0, copyright Deadcode and the Radiance contributors; see [LICENSE](LICENSE) and [NOTICE](NOTICE). BigCherry's
additions are Apache-2.0 too. Models keep their own licences.
