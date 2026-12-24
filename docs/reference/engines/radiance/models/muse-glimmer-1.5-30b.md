# Muse Glimmer 1.5 30B

A dense model by Meta, served from the IQ8R community conversion with its DFlash2 drafter in the container. Two configs
ship: tensor-parallel over two RX 7900 XTX cards, or over those two and a Radeon AI PRO R9700 with an uneven split.
Neither uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

Published bundle [2121.3.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2121.3.0), 24 December 2026; upstream Radiance 2.12.1 (`60883f8843138c6ba481adb0039cfbe724a920be`). [Gate E](../../../../evidence/2026-12-24-radiance-2121.3.0/README.md) passed.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| glimmer15-tp2-xtx-iq8r | 271.6 | 2737 | 120.2 | 385.0 | 48.1 |
| glimmer15-tp3-iq8r | 287.0 | 2279 | 130.6 | 297.4 | 37.2 |

* Aggregate divided by eight submitted requests, not individually measured stream rates; four-slot layouts queue excess requests. Decode and prefill are client wall-time samples, not engine-only rates. Real load uses different prompts from the short samples. See the evidence for easy-prompt throughput, engine step counters, mixed-load TTFT and repeatability. KLD, top-1 agreement, draft acceptance and long-context capacity remain unqualified.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp2-xtx-iq8r](../../../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

Both configs run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). TP3 stays on int8: its 16/8 prefill still
uses the slow kernel.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
