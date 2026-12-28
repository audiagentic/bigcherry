# Muse Glimmer 1.5 30B

Muse Glimmer is served from the IQ8R community conversion with its DFlash2 drafter. Production splits the model across two RX 7900 XTX cards and a Radeon AI PRO R9700 with BF16 keys and INT8 values. Release 2130.5.0 used the two-card preset, now available for testing. Neither uses a helper card. See [GPU layouts](../LAYOUTS.md) and [context length](README.md).

## Performance

Published bundle [2130.8.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.8.0), 28 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [partial release measurements](../../../../evidence/2026-12-28-radiance-2130.8.0/README.md) are from the published archive. Full Gate E qualification is not yet recorded. Earlier releases are retained in the [Gate E evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

No completed current-release measurement for this layout was available when the record was captured. Exact-release quality and long-context concurrency remain unqualified.

Earlier [layout comparisons](../../../../evidence/2026-12-27-glimmer-production/README.md) and [windowed decode experiments](../../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md) remain evidence for configuration and kernel choices. Bundle 2130.8.0 includes matrix-core decode and verification for sliding-window layers on R9700 with BF16 keys and INT8 values. Those development measurements do not qualify the released bundle.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp3-iq8r-bf16i8](../../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (2,428,464) | 16/8 | Production, exact exchange, DFlash2 width 7 |
| [glimmer15-tp2-xtx-iq8r](../../../../../layouts/radiance/test/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../layouts/radiance/test/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

All three layouts run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). The INT8 TP3 and two-card layouts remain available for testing. See the [three-card start and speed comparison](../../../../evidence/2026-12-27-glimmer-production/README.md) for the production choice.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
