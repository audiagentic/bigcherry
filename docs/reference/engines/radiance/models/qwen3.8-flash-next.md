# Qwen3.8-Flash-Next

A mixture-of-experts model with 48 layers and a built-in MTP drafter. The standard container keeps an FP8 trunk with
IQ4R routed experts; the tensor-parallel configs use the `hcbf16` container (W4NL64 experts, int8 trunk). The
recommended config, [flashnext-4gpu](configs/flashnext-4gpu.md), runs the engine on a Radeon AI PRO R9700 and spreads
the routed experts over remote helper processes on two RX 7900 XTX cards (the hottest experts) and an RX 6900 XT (a
share of the coldest). See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Performance

Published bundle [2130.8.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.8.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [partial release measurements](../../../../evidence/2026-12-28-radiance-2130.8.0/README.md) are from the published archive. Full Gate E qualification is not yet recorded. Earlier releases are retained in the [Gate E evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flashnext-4gpu | 170.0 | 3845 | 139.5 | 248.4 | 31.1 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| flashnext-4gpu | 160.9 | 341.5 | 2.09 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session qualification remain outstanding.

## Production changes of 29 December 2026

The production `flashnext-4gpu` layout changed three times after the release tables above, which have none of these
changes. Each was measured separately against the layout as it then was, so the gains do not add up to one figure, and the
three together have not been compared with the 2130.8.0 layout.

| Change | Measured | Conditions and limits |
| --- | --- | --- |
| Drafts up to four tokens, adaptive depth, `spechub` kernels, a small helper lane of five rows | **+6.5 to +23 %** tokens a second over three drafts at 1, 2, 4 and 8 clients, temperature 0.8, in both run orders; at temperature 0 with several clients small and mixed (-3 to +9 %) | 2130.9.0, `efficient` power; needs 2130.9.0 or later. The output distribution check passed with the earlier single hand-off lane and was not repeated with two ([measurements](../../../../evidence/ENG22-law/README.md)) |
| Two helper hand-off lanes, the one in use queued ahead | **24 to 46 % less time a decode step** at 2 to 8 clients, unchanged at 1; same replies | Card run of 26 December with three drafts and lanes of 4 and 32 rows; production now has 5 and 32 ([measurements](../../../../evidence/2026-12-26-rsc56-step-b/README.md)) |
| Expert placement by a learned ranking (`flashnext-rum57.hot-first`) | **Prose prompts of 27K tokens read 8 to 9 % faster** (8.65 and 8.71 s down to 7.93 s), on two excerpts of one novel only (the opening and chapter XL of *Pride and Prejudice*); eight-client decode and code prompts level | 128 one-client prompts: +0.5 % (95 % interval -0.7 to +1.7). No reply matched word for word at temperature 0; KL +0.0014 (95 % interval -0.0048 to +0.0103), so no quality loss is shown and a small one is not excluded ([measurements](../../../../evidence/RUM57/README.md)) |

The ranking is a fixed file learned from earlier traffic. Experts do not move while serving.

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
