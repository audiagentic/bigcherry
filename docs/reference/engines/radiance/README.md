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

The [REL02 evidence](../../../evidence/2026-11-30-rel02-2.4.1-regression/README.md)
describes the candidate build, not a fresh benchmark of the latest release artifact.

- [Qwen3.8-27B](models/qwen3.8-27b.md): 2,286 tok/s at 44K prefill,
  121.8 tok/s single-stream and 290.1 tok/s across six streams under the
  former R9700 undervolt. Separate BF16 comparison: 0.000836 mean KLD
  and 97.852% top-1 agreement.
- [Qwen3.8-Flash-Next](models/qwen3.8-flash-next.md): 3,707 tok/s document
  prefill, 2,424 tok/s Long-7 and 2,481 tok/s Long-8 at stock power with
  live placement off. Decode measurements are step latency.
- [Qwen3.6-35B-A3B](models/qwen3.6-35b-a3b.md): no end-to-end v2.4.1 benchmark to report.
