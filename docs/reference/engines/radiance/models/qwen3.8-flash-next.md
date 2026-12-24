# Qwen3.8-Flash-Next

A mixture-of-experts model with 48 layers and a built-in MTP drafter. The standard container keeps an FP8 trunk with
IQ4R routed experts; the tensor-parallel configs use the `hcbf16` container (W4NL64 experts, int8 trunk). The
recommended config, [flashnext-4gpu](configs/flashnext-4gpu.md), runs the engine on a Radeon AI PRO R9700 and spreads
the routed experts over remote helper processes on two RX 7900 XTX cards (the hottest experts) and an RX 6900 XT (a
share of the coldest). See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). [Gate E](../../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 149.9 | 3911 | 136.4 | 203.0 | 25.4 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. See the evidence for easy-prompt throughput, engine step counters, mixed-load TTFT and repeatability. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Engine | Helpers | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [flashnext-4gpu](configs/flashnext-4gpu.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail, 25% share) | 524,288 x 8 (524,288) | i8 | Recommended; helper-row combine |
| [flashnext-4gpu-bf16i8](configs/flashnext-4gpu-bf16i8.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | bf16 keys / int8 values | Cache-format variant |
| [flashnext-2xtx](configs/flashnext-2xtx.md) | R9700 (TP1) | XTX pair (head) | 524,288 x 8 (524,288) | i8 | Three cards |
| [flashnext-2xtx-combine](configs/flashnext-2xtx-combine.md) | R9700 (TP1) | XTX pair (head) | 524,288 x 8 (524,288) | i8 | With the helper-row combine |
| [flashnext-2xtx-rdna2-head](configs/flashnext-2xtx-rdna2-head.md) | R9700 (TP1) | XTX pair (head, share 5), RX 6900 XT (head, share 1) | 524,288 x 8 (524,288) | i8 | RX 6900 XT takes a few hot experts |
| [flashnext-2xtx-rdna2-tail](configs/flashnext-2xtx-rdna2-tail.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | No combine |
| [flashnext-2xtx-rdna2-tail-combine](configs/flashnext-2xtx-rdna2-tail-combine.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | flashnext-4gpu's settings, full tail budget |
| [flashnext-tp2xtx](configs/flashnext-tp2xtx.md) | XTX pair (TP2) | R9700 (head), RX 6900 XT (tail) | 524,288 x 8 (524,288) | i8 | `hcbf16` container |
| [flashnext-tp2xtx-r9700](configs/flashnext-tp2xtx-r9700.md) | XTX pair (TP2) | R9700 (head) | 524,288 x 8 (524,288) | i8 | `hcbf16` container |
| [flashnext-r9700](configs/flashnext-r9700.md) | R9700 (TP1) | none | 524,288 x 8 (524,288) | i8 | Experts tiered to host memory, n-gram table on disk |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
