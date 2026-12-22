# Qwen3.8-Flash-Next

A mixture-of-experts model with 48 layers and a built-in MTP drafter. The standard container keeps an FP8 trunk with
IQ4R routed experts; the tensor-parallel configs use the `hcbf16` container (W4NL64 experts, int8 trunk). The
recommended config, [flashnext-4gpu](configs/flashnext-4gpu.md), runs the engine on a Radeon AI PRO R9700 and spreads
the routed experts over remote helper processes on two RX 7900 XTX cards (the hottest experts) and an RX 6900 XT (a
share of the coldest). See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

| Config | Release | Decode, 1 stream | Decode, 4 streams | Prefill, 1 stream | Evidence |
| --- | --- | ---: | --- | --- | --- |
| [flashnext-4gpu](configs/flashnext-4gpu.md) | 2110.11.0 | 149.7 tok/s | not measured | about 3,890 tok/s at about 1,000 tokens | [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) |
| [flashnext-4gpu](configs/flashnext-4gpu.md) | 2090.27.5 | 134.5 tok/s | not measured | about 3,749 tok/s at about 1,000 tokens | [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) |

These are the release gate's single-stream runs (a 128-token completion at temperature 0 for decode, a prompt of
about 1,000 tokens with one generated token for prefill), not capacity measurements. The other configs are not
measured by the gate. Per-release rows and earlier records:
[Qwen3.8-Flash-Next metrics](metrics/qwen3.8-flash-next.md).

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Engine | Helpers | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [flashnext-4gpu](configs/flashnext-4gpu.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail, 25% share) | 262,144 x 8 | fp8 | Recommended; helper-row combine |
| [flashnext-4gpu-bf16i8](configs/flashnext-4gpu-bf16i8.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 262,144 x 4 | bf16 keys / int8 values | Cache-format variant |
| [flashnext-2xtx](configs/flashnext-2xtx.md) | R9700 (TP1) | XTX pair (head) | 262,144 x 8 | fp8 | Three cards |
| [flashnext-2xtx-combine](configs/flashnext-2xtx-combine.md) | R9700 (TP1) | XTX pair (head) | 262,144 x 8 | fp8 | With the helper-row combine |
| [flashnext-2xtx-rdna2-head](configs/flashnext-2xtx-rdna2-head.md) | R9700 (TP1) | XTX pair (head, share 5), RX 6900 XT (head, share 1) | 262,144 x 8 | fp8 | RX 6900 XT takes a few hot experts |
| [flashnext-2xtx-rdna2-tail](configs/flashnext-2xtx-rdna2-tail.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 262,144 x 8 | fp8 | No combine |
| [flashnext-2xtx-rdna2-tail-combine](configs/flashnext-2xtx-rdna2-tail-combine.md) | R9700 (TP1) | XTX pair (head), RX 6900 XT (tail) | 262,144 x 8 | fp8 | flashnext-4gpu's settings, full tail budget |
| [flashnext-tp2xtx](configs/flashnext-tp2xtx.md) | XTX pair (TP2) | R9700 (head), RX 6900 XT (tail) | 131,072 x 8 | fp8 | `hcbf16` container |
| [flashnext-tp2xtx-r9700](configs/flashnext-tp2xtx-r9700.md) | XTX pair (TP2) | R9700 (head) | 65,536 x 6 | fp8 | `hcbf16` container |
| [flashnext-r9700](configs/flashnext-r9700.md) | R9700 (TP1) | none | 8,192 x 1 | fp8 | Experts tiered to host memory, n-gram table on disk |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
