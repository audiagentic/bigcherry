# Qwen3.8-Flash-Next

The [shipped layout](../../../../../engines/radiance/configs/flashnext-4gpu.yaml)
uses an R9700 engine GPU, two RX 7900 XTX helpers and an RX 6900 XT helper. See the [GPU layout guide](../LAYOUTS.md)
for setup, and [release validation](../README.md#release-validation) for the
results recorded against published bundles.

## Deployment configuration

| Setting | Shipped configuration |
| --- | --- |
| Model precision | FP8 / IQ4R MoE |
| Maximum context per session | 262,144 tokens |
| Configured concurrent sessions | 8 |
| Deployment topology | 1 engine GPU (TP1): R9700; 3 remote expert helpers: 2 × RX 7900 XTX + RX 6900 XT |
| Attention cache precision | FP8 |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and context lengths, active stream count and deployment topology.

## Performance

No exact-current-release prefill or decode throughput measurements have been
verified for publication here. Report prompt processing (prefill) and output
generation (decode) separately in tokens/s, with the release, upstream pin,
precision, GPU layout, workload, context length, cache state, stream count and
evidence link. Include time to first token, output quality and concurrent
throughput when measured. Do not carry older or candidate results forward as
current-release results.
