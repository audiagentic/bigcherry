# Muse Glimmer 1.5 30B

Muse Glimmer is served from the IQ8R community conversion with its DFlash2 drafter. Production splits the model across two RX 7900 XTX cards and a Radeon AI PRO R9700 with BF16 keys and INT8 values. Release 2130.5.0 used the two-card preset, now available for testing. Neither uses a helper card. See [GPU layouts](../LAYOUTS.md) and [context length](README.md).

## Performance

Published bundle [2130.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.5.0), 27 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) passed for the listed presets (archive `26f10777`). The [2130.1.0 measurements](../../../../evidence/2026-12-25-radiance-2130.1.0/README.md) remain historical evidence.

| Preset | Decode t/s | Prefill t/s | Real 1 t/s | Real 8 aggregate t/s | Real 8 per submitted request t/s* |
| --- | ---: | ---: | ---: | ---: | ---: |
| glimmer15-tp2-xtx-iq8r (test layout) | 286.5 | 2761 | 115.8† | 359.6 | 45.0 |
| glimmer15-tp3-iq8r (test layout) | 283.3 | 2292 | 127.8 | 340.2 | 42.5 |

| Preset | Repetitive 1 t/s | Repetitive 8 aggregate t/s | Mixed-load first token (s) |
| --- | ---: | ---: | ---: |
| glimmer15-tp2-xtx-iq8r (test layout) | 277.2 | 776.6 | 6.58 |
| glimmer15-tp3-iq8r (test layout) | 284.6 | 644.5 | 7.27 |

* Aggregate divided by eight submitted requests, not individually measured stream rates. Decode is a 128-token client wall-time sample; prefill is a roughly 1,000-token prompt with one generated token. Real and repetitive loads are separate workloads. Exact-release KLD, reference top-1 agreement, draft acceptance, individual stream rates and maximum-context multi-session capacity remain unqualified.

† Includes a stall of about a second outside the decode steps, cause unknown; time and tokens per step were unchanged. 2130.4.0 measured 128.7 for Glimmer on two cards.

The production layout is newer than the release. Its time per decode step on one build, against the same three cards with
an INT8 cache ([GLM15](../../../../planning/completed/run-glimmer-tp3/GLM15.md)):

| Clients | 16/8 (production) | INT8 | Two cards, 16/8 (another build) |
| --- | ---: | ---: | ---: |
| 1 | 23.3 ms | 23.45 ms | about 2 % behind three cards |
| 4 | 38.1 ms | 38.3 ms | 35.0 ms |
| 8 | 59.5 ms | 59.9 ms | 53.6 ms |

A cold prompt of 33,000 tokens took 12.7 to 13.6 s to the first token. Three cards are slower than two from four clients
on and hold half as much cache again.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp3-iq8r-bf16i8](../../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (2,428,464) | 16/8 | Production, exact exchange, DFlash2 width 7 |
| [glimmer15-tp2-xtx-iq8r](../../../../../layouts/radiance/test/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../layouts/radiance/test/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

All three layouts run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). The INT8 TP3 and two-card layouts remain available for testing. The release tables above describe earlier measurements. See the [three-card start and speed comparison](../../../../evidence/2026-12-27-glimmer-production/README.md) for the production choice.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
