# Qwen3.8-27B

A dense model, served from upstream's IQ8R container with the DFlash drafter inside. The recommended config,
[qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md), runs it tensor-parallel over two RX 7900 XTX cards and one
Radeon AI PRO R9700 with an uneven split. See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

| Config | Release | Decode, 1 stream | Decode, 4 streams | Prefill, 1 stream | Evidence |
| --- | --- | ---: | --- | --- | --- |
| [qwen27b-tp3-q8](configs/qwen27b-tp3-q8.md) | 2110.11.0 | 219.6 tok/s | not measured | about 2,695 tok/s at about 1,000 tokens | [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) |
| [qwen27b-tp3-q8](configs/qwen27b-tp3-q8.md) | 2090.27.5 | 214.8 tok/s | not measured | about 2,435 tok/s at about 1,000 tokens | [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) |

These are the release gate's single-stream runs (a 128-token completion at temperature 0 for decode, a prompt of
about 1,000 tokens with one generated token for prefill), not capacity measurements. The other configs are not
measured by the gate. Per-release rows and earlier records: [Qwen3.8-27B metrics](metrics/qwen3.8-27b.md).

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md) | XTX, XTX, R9700 (TP3) | 819,200 x 8 | bf16 keys / int8 values | Recommended; YaRN ×4, prefill governor, host KV tier |
| [qwen27b-tp3-q8](configs/qwen27b-tp3-q8.md) | XTX, XTX, R9700 (TP3) | 8,192 x 8 | bf16 keys / int8 values | Short sessions; the layout the release gate runs |
| [qwen27b-tp3-q8-capacity](configs/qwen27b-tp3-q8-capacity.md) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | bf16 keys / int8 values | Resident context; draft depth 3 |
| [qwen27b-tp3-long-q8-bf16](configs/qwen27b-tp3-long-q8-bf16.md) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | bf16 | No cache rounding; no host KV tier |
| [qwen27b-2xtx](configs/qwen27b-2xtx.md) | two XTX (TP2) | 8,192 x 6 | bf16 keys / int8 values | Two RDNA3 cards only |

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
