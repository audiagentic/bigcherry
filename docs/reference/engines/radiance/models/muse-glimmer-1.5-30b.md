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
| RAM cache, `overlap`, size `auto` | conversations that leave VRAM return without being read again |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; in current source since 29 December) |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: the `copy-all` cache method, early prefix publication, the prefill governor, YaRN (not needed for 1,048,576 tokens) and the RAM cache integrity check. No helper card is used.

## Performance

[Radiance 2130.9.0 measurements](../../../../evidence/2026-12-29-glm16-exchange/README.md) used eight concurrent code reviews, stock power and three rounds per start. The only change was adding `ts_coded_min=524288` to the all-reduce pin.

| Launch order | Plain tok/s | Coded tok/s | Gain |
| --- | ---: | ---: | ---: |
| Plain then coded | 142.64 | 146.18 | 2.48% |
| Coded then plain | 144.26 | 152.95 | 6.03% |

The threshold counts elements. At width 6,656, coding starts at 79 rows. Exchanges that overlap computation stay plain. Eight clients verifying three drafts each use at most 32 rows. The cold 32K prompt showed no repeatable gain.

Pinned exchange buffers across the three cards grew from about 501 to 869 MiB. Shared capacity fell by 2,064 tokens to 2,426,400. The per-request limit remains 1,048,576 tokens.

Earlier [layout comparisons](../../../../evidence/2026-12-27-glimmer-production/README.md) and [windowed decode experiments](../../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md) remain evidence for configuration and kernel choices. Bundle 2130.8.0 includes matrix-core decode and verification for sliding-window layers on R9700 with BF16 keys and INT8 values. Those development measurements do not qualify the released bundle.

## Production changes of 29 December 2026

The production layout now drafts a shorter block when two or more sequences are decoding (`draft-short-from: 2`: three
drafts in four rows instead of seven). It needs 2130.9.0 or later.

| Clients | Tokens a second, against seven drafts |
| --- | --- |
| 1 | unchanged |
| 4 | **+4 to +8 %** |
| 8 | **+10 to +19 %** |

Sampled medians at temperature 0.8 from two run orders, stock power, on the development build that became 2130.9.0
([runs](../../../../planning/completed/tuning-radiance-engine/ENG22.md)). With several clients, greedy replies differ from
those of the seven-draft block. A reference check of the output distribution passed; a sampled check stopped on one cell
that an independent repeat did not reproduce. Equal distributions are not established
([checks](../../../../evidence/ENG22-law/README.md)).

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
