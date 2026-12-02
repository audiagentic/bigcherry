# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.4.1** to run inference across
mixed-generation AMD GPUs. An RDNA4 card can run the engine while RDNA2
and RDNA3 helpers process selected experts. The right layout depends on
the model, VRAM and bandwidth across the cards.

## What BigCherry adds

| Area | What it does |
| --- | --- |
| AMD kernel libraries | Add matrix, attention, quantisation and reduction kernels across RDNA2, RDNA3 and RDNA4. |
| Remote experts | Send selected MoE expert work to helper GPUs; placement can account for the cards' memory and bandwidth. |
| Serving tools | Check a model and layout against available memory and record the configuration for replay. |

The [patch and component catalogue](ENHANCEMENTS.md) explains each change
and shows its validation status. A validated package is not necessarily
enabled in every build.

## Choose a layout

Start with the [configuration examples](../../../../engines/radiance/configs/README.md)
and then follow the [build and serving runbook](RUNBOOK.md). See the
[scheduler and patch history](IMPLEMENTATION_NOTES.md) for technical details.

## Radiance v2.4.1 benchmarks

These are the recorded results for the current **upstream pin**. They come
from the [REL02 candidate](../../../evidence/2026-11-30-rel02-2.4.1-regression/README.md),
not the [bc-radiance-2041.10.0 release bundle](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2041.10.0).
No end-to-end benchmark was found for that bundle.

| Model and workload | Recorded result |
| --- | ---: |
| [27B](models/qwen3.8-27b.md), 44K document prefill | 2,286 tok/s |
| 27B, output (one stream / six streams aggregate) | 121.8 / 290.1 tok/s |
| 27B, quality against BF16 (separate run) | 0.000836 mean KLD; 97.852% top-1 |
| [Flash-Next](models/qwen3.8-flash-next.md), document / Long-7 / Long-8 prefill | 3,707 / 2,424 / 2,481 tok/s |
| Flash-Next, decode step (one stream / six streams) | 24.58 / 48.88 ms |

27B speed used the former R9700 undervolt. Flash-Next ran at stock power
with live placement off. Decode step latency is not output throughput.
