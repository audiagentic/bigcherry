# Muse Glimmer 1.5 30B

A dense model by Meta, served from the IQ8R community conversion with its DFlash2 drafter in the container. Two configs
ship: tensor-parallel over two RX 7900 XTX cards, or over those two and a Radeon AI PRO R9700 with an uneven split.
Neither uses a helper card. See [GPU layouts](../LAYOUTS.md), and [context length](README.md) for the window.

## Performance

| Config | Release | Decode, 1 stream | 8 requests, aggregate | Prefill, 1 stream | Evidence |
| --- | --- | ---: | ---: | --- | --- |
| [glimmer15-tp2-xtx-iq8r](../../../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml) | 2110.11.0 | 260.1 tok/s | 286.9 tok/s | about 1,876 tok/s at about 1,000 tokens | [Gate E](../../../../evidence/2026-11-24-gate-e-runs/README.md) |

The TP2 row was measured with the int8 KV cache the config had then. The decode and prefill columns are the release
gate's single-stream runs, not capacity measurements. The aggregate is
the gate's eight-request load on real text. The TP3 config is not part of the release gate.

## Configurations

| Config | Cards | Context per session x sessions | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp2-xtx-iq8r](../../../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 262,144 x 8 | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM; about 1.57M tokens of cache in all, so six sessions can be full at once |
| [glimmer15-tp3-iq8r](../../../../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 262,144 x 8 | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

Both configs run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The TP2 KV cache quality is measured in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). TP3 stays on int8: its 16/8 prefill still
uses the slow kernel.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
