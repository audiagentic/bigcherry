# Qwen4-35B-A3B

A mixture-of-experts model (256 routed experts a layer) with a DFlash2 drafter and a built-in n-gram embedding table
in its containers. Three configs ship: the IQ8R and IQ4R-V4 containers tensor-parallel on two RX 7900 XTX cards, and
IQ4R-V4 on one Radeon AI PRO R9700. None uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `qwen4-tp2-xtx-iq8r` — IQ8R; two RX 7900 XTX (TP2), int8 KV; 262,144 tokens × 4 configured sessions; draft width 3. The configured window and session limits are not actual workload lengths.

The timed completion uses the five-token France-capital prompt immediately after a short canary. The [load driver](../../../../../tools/lab/radiance/gate_e_load.py) warms up first, then uses 256 output tokens per request at temperature 0: repetitive number facts (easy) or eight distinct chat tasks (real). The single-stream arm runs four prompts sequentially; the aggregate arm runs eight together. Mixed load uses four 512-token chat completions and a long repeated-chat-task prompt generating 16 tokens.

| Client-side workload | Tokens/s |
| --- | ---: |
| 128-token temperature-0 completion, one stream | 250.3 |
| Easy-text load, one stream | 294.7 |
| Easy-text load, eight requests aggregate | 757.2 |
| Real-text load, one stream | 220.8 |
| Real-text load, eight requests aggregate | 525.1 |

| Engine decode, one stream | ms/step | Client completion tokens per engine step |
| --- | ---: | ---: |
| Easy text | 11.15 | 3.44 |
| Real text | 11.12 | 2.59 |

The long prompt's mixed-load first-token time was 5.19 s and the pause was 0.36 s; repeat checks passed 4/4 with no failures. Aggregate rates are not measured individual stream rates. The gate explicitly treats Qwen4 short prefill and start-time readings as functional only because of shared host load; no prefill rate is published. The gate does not establish cold-cache state, detailed load prompt lengths or per-stream rates in the retained summary.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Container | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- | --- |
| [qwen4-r9700-iq4r](configs/qwen4-r9700-iq4r.md) | R9700 (TP1) | IQ4R-V4 + DFlash2 | 393,216 x 4 | int8 | Adaptive draft window over a block of 7; stock kernels only |
| [qwen4-tp2-xtx-iq4r](configs/qwen4-tp2-xtx-iq4r.md) | two XTX (TP2) | IQ4R-V4 + DFlash2 | 65,536 x 4 | int8 | Experts width-sharded |
| [qwen4-tp2-xtx-iq8r](configs/qwen4-tp2-xtx-iq8r.md) | two XTX (TP2) | IQ8R + DFlash2 | 262,144 x 4 | int8 | 128 whole experts a layer on each card, tiled expert weights |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.
