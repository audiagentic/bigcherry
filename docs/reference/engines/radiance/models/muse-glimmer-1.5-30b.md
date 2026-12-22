# Muse Glimmer 1.5 30B

A dense model by Meta, served from the IQ8R community conversion with its DFlash2 drafter in the container. Two configs
ship: tensor-parallel over two RX 7900 XTX cards, or over those two and a Radeon AI PRO R9700 with an uneven split.
Neither uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2110.13.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2110.13.0), 22 December 2026; upstream Radiance 2.11.0 (`127f164786e107d2c93c7021d9711db1c06a4a43`), runtime archive `4e849707`. [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) passed on the published archive at stock power. A concurrent engine build and 55 GB model copy shared the host; these observations are not controlled peak-speed benchmarks.

Tested preset: `glimmer15-tp2-xtx-iq8r` — IQ8R; two RX 7900 XTX (TP2), bf16 keys / int8 values; 262,144 tokens × 8 configured sessions; draft width 7. The configured window and session limits are not actual workload lengths.

The timed completion uses the five-token France-capital prompt immediately after a short canary. The [load driver](../../../../../tools/lab/radiance/gate_e_load.py) warms up first, then uses 256 output tokens per request at temperature 0: repetitive number facts (easy) or eight distinct chat tasks (real). The single-stream arm runs four prompts sequentially; the aggregate arm runs eight together. Mixed load uses four 512-token chat completions and a long repeated-chat-task prompt generating 16 tokens.

| Client-side workload | Tokens/s |
| --- | ---: |
| 128-token temperature-0 completion, one stream | 263.5 |
| Short prefill (~1,000 prompt tokens, one output token) | 2,730 |
| Easy-text load, one stream | 254.8 |
| Easy-text load, eight requests aggregate | 558.9 |
| Real-text load, one stream | 114.4 |
| Real-text load, eight requests aggregate | 275.6 |

| Engine decode, one stream | ms/step | Client completion tokens per engine step |
| --- | ---: | ---: |
| Easy text | 26.93 | 7.06 |
| Real text | 27.44 | 3.36 |

The long prompt's mixed-load first-token time was 6.82 s and the pause was 1.14 s; repeat checks passed 4/4 with no failures. Aggregate rates are not measured individual stream rates. The gate does not establish cold-cache state, detailed load prompt lengths or per-stream rates in the retained summary.

Current-release KLD, top-1 agreement, measured draft acceptance and long-context capacity/quality are not established by this gate. Earlier results remain in the linked evidence rather than the current-release comparison.

## Configurations

| Config | Cards | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp2-xtx-iq8r](../../../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 262,144 x 8 | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM; about 1.57M tokens of cache in all, so six sessions can be full at once |
| [glimmer15-tp3-iq8r](../../../../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

Both configs run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). TP3 stays on int8: its 16/8 prefill still
uses the slow kernel.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
