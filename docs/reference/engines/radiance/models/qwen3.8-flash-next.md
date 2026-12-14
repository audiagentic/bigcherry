# Qwen3.8-Flash-Next

The [shipped layout](../../../../../engines/radiance/configs/flashnext-4gpu.yaml)
uses an R9700 engine GPU, two RX 7900 XTX helpers and an RX 6900 XT helper. See the [GPU layout guide](../LAYOUTS.md)
for setup, and [release validation](../README.md#release-validation) for the
results recorded against published bundles.

## Performance

No exact-current-release prefill or decode throughput measurements have been
verified for publication here. Report prompt processing (prefill) and output
generation (decode) separately in tokens/s, with the release, upstream pin,
precision, GPU layout, workload, context length, cache state, stream count and
evidence link. Include time to first token, output quality and concurrent
throughput when measured. Do not carry older or candidate results forward as
current-release results.
