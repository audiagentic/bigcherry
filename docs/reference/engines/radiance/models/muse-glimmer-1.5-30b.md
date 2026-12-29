# Muse Glimmer 1.5 30B

Muse Glimmer is served from the IQ8R community conversion with its DFlash2 drafter. Production splits the model across two RX 7900 XTX cards and a Radeon AI PRO R9700 with BF16 keys and INT8 values. Release 2130.5.0 used the two-card preset, now available for testing. Neither uses a helper card. See [GPU layouts](../LAYOUTS.md) and [context length](README.md).

## Features enabled

The production layout [glimmer15-tp3-iq8r-bf16i8](../../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml), as of 29 December 2026. What each feature does across models, and its proof, is in [features](features.md); key defaults are in [settings](../SETTINGS.md). This says what is switched on, not that each was measured on this model.

| Feature | What it does here |
| --- | --- |
| Three cards, mixed generations (`tp: 3`, exact) | two RX 7900 XTX and one R9700 share the model |
| Uneven split (`tp-ownership`) | both XTX hold a copy of the first of the two KV heads and the R9700 holds the second; query heads 8/8/16 and feed-forward rows 7,424/7,424/5,120, so the R9700 takes half the query heads and fewer rows |
| All-reduce through host memory, tuned in pieces | less waiting on the slow PCIe link (`p2p: off`, `tune-pin`) |
| Overlapped prefill | automatic for Glimmer; faster first token on long prompts |
| DFlash2 drafting, 7 tokens, block verify | a shorter block once 2 sequences are decoding (`draft-short-from: 2`); the head is kept on repeated text (`draft-hybrid: off`) |
| `prefill-interleave: auto:1` | automatic number of decode steps between prompt chunks |
| `bf16_i8` KV cache | BF16 keys and INT8 values |
| Vision tower in host RAM | leaves VRAM to the KV cache |
| RAM cache, `copy-all`, size `auto` | conversations that leave VRAM return without being read again |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; in current source since 29 December) |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: the `overlap` cache method, early prefix publication, the prefill governor, YaRN (not needed for 1,048,576 tokens) and the RAM cache integrity check. No helper card is used.

## Performance

Published bundle [2130.10.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.10.0), 29 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [release measurements](../../../../evidence/2026-12-29-radiance-2130.10.0/README.md) record Gate E passing on five production presets at layout revision `8ef171a4f`. Layouts are separate from the runtime; later layout changes are not covered.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| glimmer15-tp3-iq8r-bf16i8 | 296.8 | 2321 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| glimmer15-tp3-iq8r-bf16i8 | 135.5 | 425.8 | 305.3 | 684.7 | 6.84 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. The 27B quick figures are from a separate quiet repeat of the same release; its original quick sample was affected by host load. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

## Production changes of 29 December 2026

The benchmark layout uses short drafting from two decoding sequences. The subsequent production change enables coded exchange for large prompt steps; it is not included in the measured layout revision. Earlier [exchange evidence](../../../../evidence/2026-12-29-glm16-exchange/README.md), [drafting evidence](../../../../evidence/ENG22-law/README.md) and [windowed decode evidence](../../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md) describe the configuration choices and their limits.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp3-iq8r-bf16i8](../../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (2,426,400) | 16/8 | Production, exact exchange with coding on large prompt steps, DFlash2 width 7 |
| [glimmer15-tp2-xtx-iq8r](../../../../../layouts/radiance/test/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../layouts/radiance/test/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

The two test layouts run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). Production uses the host's default power profile, on
trial since 29 December 2026; `power: {profile: stock}` goes back. The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). The INT8 TP3 and two-card layouts remain available for testing. See the [three-card start and speed comparison](../../../../evidence/2026-12-27-glimmer-production/README.md) for the production choice.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.

## Radiance 2.14.0 candidate

The [stock-power comparison](../../../../evidence/2026-12-29-rum79-radiance-2140/window.md) measured 22.39 and 33.26 ms per decode step on easy prompts at one and eight clients. Real prompts took 22.64 and 33.79 ms per step. The cold long prompt reached its first response in 2.577 s. Gate E will replace these candidate figures after release.
