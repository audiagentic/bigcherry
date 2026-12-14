# Qwen3.8-27B

The [shipped layout](../../../../../engines/radiance/configs/qwen27b-tp3-long-q8.yaml)
uses two RX 7900 XTX cards and one Radeon AI PRO R9700. See the [GPU layout guide](../LAYOUTS.md)
for setup, and [release validation](../README.md#release-validation) for the
results recorded against published bundles.

## Deployment configuration

| Setting | Shipped configuration |
| --- | --- |
| Model precision | IQ8R |
| Maximum context per session | 262,144 tokens |
| Configured concurrent sessions | 8 |
| Deployment topology | 3 engine GPUs (TP3): R9700 + 2 × RX 7900 XTX; no remote helpers |
| Attention cache precision | BF16 keys / INT8 values |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and context lengths, active stream count and deployment topology.

## Performance

No exact-current-release prefill or decode throughput measurements have been
verified for publication here. Report prompt processing (prefill) and output
generation (decode) separately in tokens/s, with the release, upstream pin,
precision, GPU layout, workload, context length, cache state, stream count and
evidence link. Include time to first token, output quality and concurrent
throughput when measured. Do not carry older or candidate results forward as
current-release results.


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
