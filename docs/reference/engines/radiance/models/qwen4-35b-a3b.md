# Qwen4-35B-A3B

A mixture-of-experts model (256 routed experts a layer) with a DFlash2 drafter and a built-in n-gram embedding table
in its containers. Production is the IQ8R container tensor-parallel on two RX 7900 XTX cards.
The IQ4R-V4 container on the same two cards or on one Radeon AI PRO R9700 is a test layout. Two IQ8R layouts with helper
cards are [tests](../../../../../layouts/radiance/test/README.md) too: they are slower than the two XTX alone ([record](../../../../evidence/2026-12-23-qwen4-helper-layouts/README.md)). See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2130.8.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.8.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [partial release measurements](../../../../evidence/2026-12-28-radiance-2130.8.0/README.md) are from the published archive. Full Gate E qualification is not yet recorded. Earlier releases are retained in the [Gate E evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

The Qwen4 run completed while compiler workloads were active. Its observed rates are retained in evidence, not the release comparison; a quiet rerun is needed. Exact-release quality and long-context concurrency remain unqualified.

Bundle 2120.9.0 added packed GQA8 cache support on the R9700; INT8 remains the serving default. The [patch detail](../../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md) and [kernel and startup evidence](../../../../evidence/2026-12-23-rsc46-r9700/README.md) describe the provisional 2.12.1 qualification, not model quality or throughput on this release.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Container | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | R9700 (TP1) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Adaptive draft window over a block of 7; stock kernels only |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | two XTX (TP2) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Experts width-sharded |
| [qwen4-tp2-xtx-iq8r](configs/qwen4-tp2-xtx-iq8r.md) | two XTX (TP2) | IQ8R + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Production; 128 whole experts a layer on each card, tiled expert weights |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
