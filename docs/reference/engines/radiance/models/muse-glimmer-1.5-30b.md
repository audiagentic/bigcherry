# Muse Glimmer 1.5 30B

A dense model by Meta, served from the IQ8R community conversion with its DFlash2 drafter in the container. Two configs
ship: tensor-parallel over two RX 7900 XTX cards, or over those two and a Radeon AI PRO R9700 with an uneven split.
Neither uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2120.9.1](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2120.9.1), 23 December 2026; upstream Radiance 2.12.0 (`45bdf760b6269c60f172a84ff5cad84107717569`). [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) records the previous bundle 2120.8.3; it does not establish results for 2120.9.1.

Exact-release throughput, latency, KLD, top-1 agreement, draft acceptance and long-context capacity have not been verified. Earlier measurements remain in the linked evidence and are not current-release comparisons.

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
