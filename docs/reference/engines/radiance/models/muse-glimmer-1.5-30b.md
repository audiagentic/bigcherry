# Muse Glimmer 1.5 30B

A dense model by Meta, served from the IQ8R community conversion with its DFlash2 drafter in the container. Two layouts are documented: tensor-parallel over two RX 7900 XTX cards, or over those two and a Radeon AI PRO R9700 with an uneven split.
The three-card layout remains a test configuration; the two-card layout is the production preset in 2130.5.0. Neither uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2130.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.5.0), 27 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). Exact-bundle throughput, prefill, latency, KLD, reference top-1 agreement, draft acceptance and long-context concurrency are not yet qualified in the retained release evidence. The latest recorded [Gate E results](../../../../evidence/2026-11-24-gate-e-runs/README.md) are for 2130.4.0, not 2130.5.0. The [2130.1.0 measurements](../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp2-xtx-iq8r](../../../../../layouts/radiance/production/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../layouts/radiance/test/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

Both configs run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). The listed TP3 preset stays on INT8; a separate packed BF16-key/INT8-value test layout is not a production preset.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
