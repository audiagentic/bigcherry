# Qwen4-35B-A3B

A mixture-of-experts model (256 routed experts a layer) with a DFlash2 drafter and a built-in n-gram embedding table
in its containers. Three configs ship: the IQ8R and IQ4R-V4 containers tensor-parallel on two RX 7900 XTX cards, and
IQ4R-V4 on one Radeon AI PRO R9700. Two IQ8R layouts with helper cards are
[candidates](../../../../../engines/radiance/configs/candidates/README.md), not shipped: they are slower than the two XTX
alone ([record](../../../../evidence/2026-12-23-qwen4-helper-layouts/README.md)). See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2120.9.1](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2120.9.1), 23 December 2026; upstream Radiance 2.12.0 (`45bdf760b6269c60f172a84ff5cad84107717569`). [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) records the previous bundle 2120.8.3; it does not establish results for 2120.9.1.

Exact-release throughput, latency, KLD, top-1 agreement, draft acceptance and long-context capacity have not been verified. Earlier measurements remain in the linked evidence and are not current-release comparisons.

Bundle 2120.9.0 added packed GQA8 cache support on the R9700; INT8 remains the serving default. The [patch detail](../../../../../engines/radiance/patches/rad0056_b16i8_kv/SUMMARY.md) and [kernel and startup evidence](../../../../evidence/2026-12-23-rsc46-r9700/README.md) describe the provisional 2.12.1 qualification, not model quality or throughput on this release.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Container | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | R9700 (TP1) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Adaptive draft window over a block of 7; stock kernels only |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | two XTX (TP2) | IQ4R-V4 + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | Experts width-sharded |
| [qwen4-tp2-xtx-iq8r](configs/qwen4-tp2-xtx-iq8r.md) | two XTX (TP2) | IQ8R + DFlash2 | 1,048,576 x 8 (1,048,688) | int8 | 128 whole experts a layer on each card, tiled expert weights |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
