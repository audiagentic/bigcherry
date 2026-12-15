# Qwen4-35B-A3B

The [shipped IQ4R-V4 layout](../../../../../engines/radiance/configs/qwen4-tp2-xtx-iq4r.yaml) uses two RX 7900 XTX GPUs with DFlash2 speculative decoding and four configured sessions of up to 65,536 tokens. See [GPU layouts](../LAYOUTS.md).

The [IQ8R layout](../../../../../engines/radiance/configs/qwen4-tp2-xtx-iq8r.yaml) runs the 8-bit container on the same pair with whole routed experts per rank (split 128,128) and no helper, with four sessions of up to 262,144 tokens (1,048,712 tokens of KV in all): 13.56 ms a decode step on 2090.26.0, the same as at 65,536-token sessions to within noise. A helper card measured slower (R9700 13.71 ms at 1 GiB, 15.39 ms at 16 GiB), the 6900 XT cannot start as a Qwen4 helper, tp3 is 14.35 ms and one R9700 is 36.1 ms.

## Deployment configuration

| Setting | Shipped configuration |
| --- | --- |
| Model precision | IQ4R-V4 |
| Maximum context per session | 65,536 tokens |
| Configured concurrent sessions | 4 |
| Deployment topology | 2 engine GPUs (TP2): 2 × RX 7900 XTX; no remote helpers |
| Attention cache precision | INT8 |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and context lengths, active stream count and deployment topology.

## Performance

Current-release prefill and decode tokens/s, time to first token, concurrent throughput and output quality have not been verified for publication here. Report these separately with release, upstream pin, precision, hardware, workload, context, cache state and stream count.

Earlier measurements, including draft-depth and context-capacity tests on releases 2090.11.1 and 2090.13.1, are retained in [technical evidence](../../../../evidence/2026-12-14-qwen4-tp2-xtx-contexts/README.md). They do not qualify as current-release performance.
