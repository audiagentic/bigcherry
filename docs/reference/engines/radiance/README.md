# Radiance in BigCherry

BigCherry builds on upstream Radiance **v2.7.0** to run inference across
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

For model-specific starting points, see [Qwen3.8-27B](models/qwen3.8-27b.md)
and [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md).

## Release validation

Find the current Radiance bundle in [BigCherry releases](https://github.com/audiagentic/bigcherry/releases).
The [release test log](../../../evidence/2026-11-24-gate-e-runs/README.md)
records which bundles passed installation and basic inference on 27B and
Flash-Next. These checks do not measure throughput or output quality.
Throughput and quality benchmarks for the current published bundle are not
available here; candidate measurements are kept in the technical evidence.
