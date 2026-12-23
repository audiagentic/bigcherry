# Qwen3.8-27B

A dense model, served from upstream's IQ8R container with the DFlash drafter inside. The recommended config,
[qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md), runs it tensor-parallel over two RX 7900 XTX cards and one
Radeon AI PRO R9700 with an uneven split. See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

Published bundle [2120.9.1](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2120.9.1), 23 December 2026; upstream Radiance 2.12.0 (`45bdf760b6269c60f172a84ff5cad84107717569`). [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) records the previous bundle 2120.8.3; it does not establish results for 2120.9.1.

Exact-release throughput, latency, KLD, top-1 agreement, draft acceptance and long-context capacity have not been verified. Earlier measurements remain in the linked evidence and are not current-release comparisons.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md) | XTX, XTX, R9700 (TP3) | 930,752 x 8 (930,752) | bf16 keys / int8 values | Recommended; YaRN ×4, prefill governor, host KV tier |
| [qwen27b-tp3-q8](configs/qwen27b-tp3-q8.md) | XTX, XTX, R9700 (TP3) | 262,144 x 8 (925,440) | bf16 keys / int8 values | The layout the release gate runs |
| [qwen27b-tp3-q8-capacity](configs/qwen27b-tp3-q8-capacity.md) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | bf16 keys / int8 values | Resident context; draft depth 3 |
| [qwen27b-tp3-long-q8-bf16](configs/qwen27b-tp3-long-q8-bf16.md) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | bf16 | No cache rounding; no host KV tier |
| [qwen27b-2xtx](configs/qwen27b-2xtx.md) | two XTX (TP2) | 262,144 x 6 (314,848) | bf16 keys / int8 values | Two RDNA3 cards only |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.

## Retired presets

These presets are no longer shipped and have no aliases:

- `qwen27b-tp3-long-q4bc`
- `qwen27b-tp3-long-q6`
- `qwen27b-tp3-long-q6bc`
- `qwen27b-tp3-long-q6bc-fp8`
- `qwen27b-tp3-q6bc`

To move to the shipped Q8 layout above, use its matching Q8 weights. Don't
point the Q8 config at the old preset's weights. See the
[runbook upgrade steps](../RUNBOOK.md#upgrade-configs-after-the-27b-and-rdna2-changes)
for checking a copied config before serving.
