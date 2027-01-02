# Muse Glimmer 1.5 30B

Muse Glimmer is served from the IQ8R community conversion with its DFlash2 drafter. Production splits the model across two RX 7900 XTX cards and a Radeon AI PRO R9700 with BF16 keys and INT8 values. Release 2130.5.0 used the two-card preset, now available for testing. Neither uses a helper card. See [GPU layouts](../LAYOUTS.md) and [context length](README.md).

![Muse Glimmer 1.5 30B: what each card holds and how one step flows](images/glimmer15-tp3-iq8r-bf16i8.svg)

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
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; from release 2130.8.0) |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: the `copy-all` cache method, early prefix publication, the prefill governor, YaRN (not needed for 1,048,576 tokens) and the RAM cache integrity check. No helper card is used.

## Performance

The current published bundle is [2140.9.2](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.9.2) (2 January 2027), pinned to upstream Radiance 2.14.0. No exact-bundle Gate E result is recorded; the latest retained pass is 2140.5.0. Earlier measurements do not qualify the current release.

Earlier results remain in the [release evidence](../../../../evidence/2026-11-24-gate-e-runs/README.md).

<details>
<summary>Historical release-test record (not current-release measurements)</summary>

<!-- generated:release -->
[Release test](../../../../evidence/2026-11-24-gate-e-runs/README.md) of BC Radiance [2140.5.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2140.5.0), 30 December 2026, stock power, production layout.

Shared KV cache: 2,499,040 tokens. Longest session: 1,048,576 tokens.

| Quick decode (t/s) | Quick prefill, 1K prompt (t/s) | Long prefill (t/s) | Long prompt (tokens) |
| ---: | ---: | ---: | ---: |
| 314.9 | 2430 | 2424 | 32,352 |

| Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| ---: | ---: | ---: | ---: | ---: |
| 137.9 | 455.3 | 306.6 | 710.2 | 6.46 |

Quick decode is a 128-token completion timed at the client. Eight-request throughput is aggregate client output. The test does not check output quality or how many full-length sessions run at once.
<!-- /generated -->

</details>

## Production changes of 29 December 2026

The measured layout shortens drafts from two decoding sequences and uses the coded exchange for large prompt steps. Earlier [exchange evidence](../../../../evidence/2026-12-29-glm16-exchange/README.md), [drafting evidence](../../../../evidence/ENG22-law/README.md) and [windowed decode evidence](../../../../evidence/2026-12-28-glimmer-windowed-decode-16-8/README.md) describe the configuration choices and their limits.

## Configurations

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [glimmer15-tp3-iq8r-bf16i8](../../../../../layouts/radiance/production/glimmer15-tp3-iq8r-bf16i8.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 | 16/8 | Production, exact exchange with coding on large prompt steps, DFlash2 width 7 |
| [glimmer15-tp2-xtx-iq8r](../../../../../layouts/radiance/test/glimmer15-tp2-xtx-iq8r.yaml) | two XTX (TP2) | 1,048,576 x 8 (1,567,472) | 16/8 (bf16 K, int8 V) | DFlash2 draft width 7, vision tower in host RAM |
| [glimmer15-tp3-iq8r](../../../../../layouts/radiance/test/glimmer15-tp3-iq8r.yaml) | XTX, XTX, R9700 (TP3) | 1,048,576 x 8 (3,695,424) | int8 | Uneven ownership: query heads 8/8/16, one KV head copied to all ranks |

The two test layouts run at stock power
([GLM12](../../../../planning/completed/run-glimmer-tp3/GLM12.md)). Production uses the host's default power profile, on
trial since 29 December 2026; `power: {profile: stock}` goes back. The earlier-release TP2 KV cache quality evidence is in
[Glimmer KV cache KLD](../../../../evidence/2026-12-22-glimmer-kv-kld/README.md). The INT8 TP3 and two-card layouts remain available for testing. See the [three-card start and speed comparison](../../../../evidence/2026-12-27-glimmer-production/README.md) for the production choice.

These configs have no separate diagram pages; the YAML files carry their settings and the reasons for them.
Configured limits do not establish simultaneous full-context capacity.
