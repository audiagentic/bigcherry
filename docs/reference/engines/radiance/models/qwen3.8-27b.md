# Qwen3.8-27B

A dense model, served from upstream's IQ8R container with the DFlash drafter inside. The recommended config,
[qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md), runs it tensor-parallel over two RX 7900 XTX cards and one
Radeon AI PRO R9700 with an uneven split. See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `qwen27b-tp3-q8` — IQ8R; two RX 7900 XTX + R9700 (TP3), bf16 keys / int8 values; 8,192 tokens × 8 configured sessions; draft width 7, reduced from two decoding sequences. The configured window and session limits are not actual workload lengths.

The timed completion uses the five-token France-capital prompt immediately after a short canary. The [load driver](../../../../../tools/lab/radiance/gate_e_load.py) warms up first, then uses 256 output tokens per request at temperature 0: repetitive number facts (easy) or eight distinct chat tasks (real). The single-stream arm runs four prompts sequentially; the aggregate arm runs eight together. Mixed load uses four 512-token chat completions and a long repeated-chat-task prompt generating 16 tokens.

| Client-side workload | Tokens/s |
| --- | ---: |
| 128-token temperature-0 completion, one stream | 219.4 |
| Short prefill (~1,000 prompt tokens, one output token) | 2,696 |
| Easy-text load, one stream | 250.1 |
| Easy-text load, eight requests aggregate | 727.8 |
| Real-text load, one stream | 155.8 |
| Real-text load, eight requests aggregate | 511.4 |

| Engine decode, one stream | ms/step | Client completion tokens per engine step |
| --- | ---: | ---: |
| Easy text | 21.31 | 5.48 |
| Real text | 21.30 | 3.53 |

The long prompt's mixed-load first-token time was 3.09 s and the pause was 1.38 s; repeat checks passed 4/4 with no failures. Aggregate rates are not measured individual stream rates. The gate does not establish cold-cache state, detailed load prompt lengths or per-stream rates in the retained summary.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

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
