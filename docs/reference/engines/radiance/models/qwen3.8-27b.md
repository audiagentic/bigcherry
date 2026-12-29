# Qwen3.8-27B

A dense model, served from upstream's IQ8R container with the DFlash drafter inside. The recommended config,
[qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md), runs it tensor-parallel over two RX 7900 XTX cards and one
Radeon AI PRO R9700 with an uneven split. See the [GPU layout guide](../LAYOUTS.md) for setup, and
[release validation](../README.md#release-validation) for the results recorded against published bundles. Window lengths and
what was tested at length are in [context length](README.md).

## Features enabled

The production layout [qwen27b-tp3-long-q8](../../../../../layouts/radiance/production/qwen27b-tp3-long-q8.yaml), as of 29 December 2026. What each feature does across models, and its proof, is in [features](features.md); key defaults are in [settings](../SETTINGS.md). This says what is switched on, not that each was measured on this model.

| Feature | What it does here |
| --- | --- |
| Three cards, mixed generations (`tp: 3`, exact) | two RX 7900 XTX and one R9700 share the model |
| Uneven split (`tp-ownership`) | KV heads 1/1/2, feed-forward rows 6,656/6,656/4,096, delta-net heads `lk` 6/6/4 and `lv` 18/18/12: the R9700 takes half the KV heads (and their query heads) and fewer rows and delta-net heads |
| All-reduce through host memory, tuned in pieces | less waiting on the slow PCIe link (`p2p: off`, `tune-pin`) |
| Same draft on every rank | automatic; stops a mixed-card fault while drafting |
| DFlash drafting, 7 tokens | a shorter block once 2 sequences are decoding (`draft-short-from: 2`); the head is kept on repeated text (`draft-hybrid: off`) |
| Drafter window in checkpoints | a prefix hit restores it instead of reading the prompt again for it |
| Overlapped (pipelined) prefill, from 256 rows | faster first token on long prompts |
| Prefill governor (budget, shortest remaining first) | long prompts do not crowd out short ones |
| `prefill-interleave: 2` | two decode steps between prompt chunks |
| `bf16_i8` KV cache | BF16 keys and INT8 values |
| Static YaRN (`yarn:4`) | one session may use the whole cache, about 930,000 tokens |
| RAM cache with the `overlap` method, size `auto` | entries still in VRAM stay reusable from host copies |
| Early prefix publication | a second request can reuse a prefix that is still being read |
| RAM cache over a model swap | `bc-serve front` keeps it (`--keep-cache ram`, the default; in current source since 29 December) |
| Nearest prefix resume | a prefix hit resumes at the nearest checkpoint (every 4,096 tokens) |
| `expert_tiered` placement, no host weight pool | dense model: the weights stay on the cards |
| Reasoning effort map | `high` and `max` requests run as `xhigh` |
| Power: host default profile | no `power` key, so the host's `default` power profile applies |

Available and off: the n-gram table (`ngram-placement: disk`; this model has none), the RAM cache integrity check (`kv-tier-verify`). No helper card is used.

## Performance

Published bundle [2130.10.0](https://github.com/audiagentic/bigcherry/releases/tag/bc-radiance-2130.10.0), 29 December 2026; upstream Radiance 2.13.0 (`fdf733d9307ee462d1ac270973b7b7c18fde8609`). The [release measurements](../../../../evidence/2026-12-29-radiance-2130.10.0/README.md) record Gate E passing on five production presets at layout revision `8ef171a4f`. Layouts are separate from the runtime; later layout changes are not covered.

| Preset | Quick decode (t/s) | Quick prefill (t/s) |
| --- | ---: | ---: |
| qwen27b-tp3-long-q8 | 199.8 | 2544 |

| Preset | Real 1 (t/s) | Real 8 aggregate (t/s) | Repetitive 1 (t/s) | Repetitive 8 aggregate (t/s) | Mixed first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen27b-tp3-long-q8 | 161.2 | 547.0 | 270.4 | 780.6 | 2.95 |

Quick decode is a 128-token completion timed at the client; prefill uses a roughly 1,000-token prompt with one generated token. The 27B quick figures are from a separate quiet repeat of the same release; its original quick sample was affected by host load. Eight-request throughput is aggregate client output, not eight individually measured stream rates. Reference KLD, top-1 agreement, draft acceptance, individual stream throughput and maximum-context concurrency remain unqualified.

See [detailed metrics](metrics/qwen3.8-27b.md).

## Configurations

Each config page has a layout diagram, the exact settings and what is stock or added.

| Config | Cards | Longest session x sessions (tokens all sessions share) | KV cache | Notes |
| --- | --- | --- | --- | --- |
| [qwen27b-tp3-long-q8](configs/qwen27b-tp3-long-q8.md) | XTX, XTX, R9700 (TP3) | 930,752 x 8 (930,752) | bf16 keys / int8 values | Recommended, and the layout the release gate runs; YaRN ×4, prefill governor, host KV tier |
| [qwen27b-tp3-q8-capacity](configs/qwen27b-tp3-q8-capacity.md) | XTX, XTX, R9700 (TP3) | 931,568 x 8 (931,568) | bf16 keys / int8 values | Resident context; draft depth 3 |
| [qwen27b-tp3-long-q8-bf16](configs/qwen27b-tp3-long-q8-bf16.md) | XTX, XTX, R9700 (TP3) | 711,328 x 8 (711,328) | bf16 | No cache rounding; prefill governor, host KV tier |
| [qwen27b-2xtx](configs/qwen27b-2xtx.md) | two XTX (TP2) | 292,448 x 8 (292,448) | bf16 keys / int8 values | Two RDNA3 cards only |

Configured limits do not establish simultaneous full-context capacity. Benchmark results must state actual prompt and
context lengths, active stream count and deployment topology.

## Retired presets

These presets are no longer shipped and have no aliases:

- `qwen27b-tp3-long-q4bc`
- `qwen27b-tp3-long-q6`
- `qwen27b-tp3-long-q6bc`
- `qwen27b-tp3-long-q6bc-fp8`
- `qwen27b-tp3-q6bc`

To move to the shipped Q8 layout above, use its matching Q8 weights. Don't
point the Q8 config at the old preset's weights. See the
[runbook upgrade steps](../RUNBOOK.md#upgrade-configs-after-the-27b-and-rdna2-changes)
for checking a copied config before serving.

## Radiance 2.14.0 candidate

The [stock-power comparison](../../../../evidence/2026-12-29-rum79-radiance-2140/window.md) measured 21.17 and 30.96 ms per decode step on easy prompts at one and eight clients. Real prompts took 21.16 and 30.96 ms per step. The cold long prompt reached its first response in 2.590 s. Gate E will replace these candidate figures after release.
