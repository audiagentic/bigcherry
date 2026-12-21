# Qwen4-35B-A3B

A mixture-of-experts model (256 routed experts a layer) with a DFlash2 drafter and a built-in n-gram embedding table
in its containers. Three configs ship: the IQ8R and IQ4R-V4 containers tensor-parallel on two RX 7900 XTX cards, and
IQ4R-V4 on one Radeon AI PRO R9700. None uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Session measurements through the managed start, stream-bench workload: decode at one stream and at 4 streams,
then cold prompts of 8K and about 16K tokens. Time to first token is a latency, not a prefill rate; prefill throughput
was not measured as a separate workload.

| Config | Release | Decode, 1 stream | Decode, 4 streams | Time to first token, 8K / ~16K | Evidence |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | 2090.27.5 | 267 to 282 tok/s (11.19 to 11.33 ms a step) | 429 to 464 tok/s | 0.86 s / 1.75 s | [summary](../../../../evidence/2026-12-16-qwen4-serving-summary/README.md) |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | 2090.27.5 | 232 to 262 tok/s (10.78 ms a step) | 346 tok/s | 1.45 s / 2.92 s | [summary](../../../../evidence/2026-12-16-qwen4-serving-summary/README.md) |
| [qwen4-tp2-xtx-iq8r](configs/qwen4-tp2-xtx-iq8r.md) | 2090.27.1 | about 180 tok/s (11.03 to 11.11 ms a step) | 328 tok/s | 1.42 s / 4.87 s | [summary](../../../../evidence/2026-12-16-qwen4-serving-summary/README.md) |

Single-stream tokens per second follows draft acceptance, so compare configs on milliseconds a step. The 4-stream
figure is the stream-bench aggregate. The IQ4R-V4 container scored a KL divergence of 0.031 and top-1 agreement of
0.916 against the stock IQ8R reference in an earlier record (the IQ8R floor: 0.019 and 0.934). Full tables and earlier
records: [Qwen4-35B-A3B metrics](metrics/qwen4-35b-a3b.md).

The release gate's run of `qwen4-tp2-xtx-iq8r` on release 2110.11.0 gave 240.6 tok/s decode on one stream, about
5,808 tok/s prefill at about 1,000 tokens, and 515.2 tok/s aggregate on eight requests ([Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md)). It is a different
workload from the table above.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Container | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | R9700 (TP1) | IQ4R-V4 + DFlash2 | 393,216 x 4 | int8 | Adaptive draft window over a block of 7; stock kernels only |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | two XTX (TP2) | IQ4R-V4 + DFlash2 | 65,536 x 4 | int8 | Experts width-sharded |
| [qwen4-tp2-xtx-iq8r](configs/qwen4-tp2-xtx-iq8r.md) | two XTX (TP2) | IQ8R + DFlash2 | 262,144 x 4 | int8 | 128 whole experts a layer on each card, tiled expert weights |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
